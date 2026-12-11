import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import wandb
import math

from dataset import download_enwik8, ByteSequenceDataset
from model import Encoder, Decoder

theta = 0.3  # max angle for noise cone in radians
n_chunks = 8

def sample_cone_noise(h, theta_max):
    """
    Sample points on the unit sphere inside a cone of half-angle theta_max around h.
    h: (..., d), assumed unit norm.
    Returns: (..., d), unit norm, with angle to h in [0, theta_max].
    """
    *batch, d = h.shape
    device, dtype = h.device, h.dtype

    # 1) tangent direction u: unit vector in the tangent space of h
    g = torch.randn(*batch, d, device=device, dtype=dtype)
    g = g - (g * h).sum(dim=-1, keepdim=True) * h
    u = F.normalize(g, dim=-1)  # (..., d), orthogonal to h, unit norm

    # 2) polar angle theta in [0, theta_max]
    # uniform on the spherical cap: cos(theta) ~ U[cos(theta_max), 1]
    c_min = math.cos(theta_max)
    cos_theta = c_min + (1.0 - c_min) * torch.rand(*batch, 1, device=device, dtype=dtype)

    sin_theta = torch.sqrt(torch.clamp(1.0 - cos_theta**2, min=0.0))

    # 3) combine: rotate e_z -> h implicitly via the (h, u) frame
    return cos_theta * h + sin_theta * u

def chunked_cos_loss(h_recon, h, k):
    *batch, n = h.shape
    d = n // k
    a = h_recon.view(*batch, k, d)
    b = h.view(*batch, k, d)
    cos_per_chunk = (a * b).sum(-1)  # (..., k), each in [-1, 1] if both unit
    return (1 - cos_per_chunk).mean()  # mean over batch and chunks

def sample_cone_noise_chunked(h, theta_max, k):
    *batch, n = h.shape
    d = n // k
    h_chunks = h.view(*batch, k, d)
    # apply your existing cone sampler per chunk
    g = torch.randn_like(h_chunks)
    g = g - (g * h_chunks).sum(-1, keepdim=True) * h_chunks
    u = F.normalize(g, dim=-1)
    c_min = math.cos(theta_max)
    cos_t = c_min + (1 - c_min) * torch.rand(*batch, k, 1, device=h.device, dtype=h.dtype)
    sin_t = torch.sqrt((1 - cos_t**2).clamp(min=0))
    noised = cos_t * h_chunks + sin_t * u
    return noised.view(*batch, n)

def init_chunked_state(batch_size, state_dim, n_chunks, device):
    #h = torch.zeros((batch_size, state_dim), device=device)
    #h[:, 0] = 1.0  # initial state with first dimension set to 1, rest 0
    #return h
    #this doesnt work - each chunk needs a 1 in the first dim!
    h = torch.zeros((batch_size, state_dim), device=device)
    chunk_size = state_dim // n_chunks
    for i in range(n_chunks):
        h[:, i * chunk_size] = 1.0
    return h

def train_model():
    wandb.init(project="recoder", config={
        "state_dim": 256,
        "batch_size": 64,
        "lr": 1e-3,
        "epochs": 3,
        "block_size": 512,
        "log_interval": 100,
        "theta": theta,  # max angle for noise cone
        "eps": 1e-7,  # small constant for numerical stability
    })
    cfg = wandb.config
    #compute how many different states could be represented on the hypersphere 
    #with a minimum angle of 2*theta between them.

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = download_enwik8()
    dataset = ByteSequenceDataset(data, block_size=cfg.block_size)
    eval_dataset = ByteSequenceDataset(data, block_size=cfg.block_size)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    eval_loader = DataLoader(eval_dataset, batch_size=cfg.batch_size, shuffle=False, drop_last=True)

    encoder = Encoder(cfg.state_dim, n_chunks=n_chunks).to(device)
    decoder = Decoder(cfg.state_dim, n_chunks=n_chunks).to(device)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=cfg.lr)

    global_step = 0
    for epoch in range(cfg.epochs):
        for batch, eval_batch in zip(loader, eval_loader):
            x_seq = batch.to(device)
            h = init_chunked_state(cfg.batch_size, cfg.state_dim, n_chunks, device)
            for t in range(x_seq.size(1)):
                x_t = x_seq[:, t]

                # encoder output on sphere
                h_next = encoder(h, x_t)

                # add noise in a cone around h_next
                h_next_noised = sample_cone_noise_chunked(h_next, theta_max=cfg.theta, k=n_chunks)

                # decoder reconstructs previous state and input
                h_recon, logits = decoder(h_next_noised)

                # cosine loss on sphere, CE loss for bytes
                loss_h = chunked_cos_loss(h_recon, h, k=n_chunks)
                loss_x = F.cross_entropy(logits, x_t)

                # cosine similarity matrix over batch
                S = h_next @ h_next.T  # (B, B)
                # penalize off-diagonal similarities
                mask = 1 - torch.eye(cfg.batch_size, device=device)
                loss_spread = (S * mask).pow(2).mean()

                # we want the mean angle to be close to 2*theta
                successive_cos_sim = (h_next * h).sum(dim=-1).mean()
                successive_cos_sim_loss = (successive_cos_sim - math.cos(3 * cfg.theta)).pow(2)

                loss = loss_h + loss_x #+ successive_cos_sim_loss

                opt.zero_grad()
                loss.backward()
                opt.step()

                if global_step % cfg.log_interval == 0:
                    wandb.log({
                        "loss/total": loss.item(),
                        "loss/cos_h": loss_h.item(),
                        "loss/ce_x": loss_x.item(),
                        "loss/spread": loss_spread.item(),
                        "loss/successive_cos_sim": successive_cos_sim_loss.item(),
                        "state/mean_cos_sim": successive_cos_sim.mean().item(),
                        "state/mean_std": h_next.std(dim=0).mean().item(),
                        "state/delta_norm": (h_next - h).norm(dim=-1).mean().item(),
                        "state/reconstruction_cos_sim": (h_recon * h).sum(dim=-1).mean().item(),
                        "state/successive_cos_sim": (h_next * h).sum(dim=-1).mean().item(),
                        "step": global_step,
                    })
                    print(f"\rEpoch {epoch+1}/{cfg.epochs}, Step {global_step}, Loss: {loss.item():.4f}", end='', flush=True)

                h = h_next.detach()
                global_step += 1
            
            with torch.no_grad():
                x_seq = eval_batch.to(device)
                h_seq = [torch.zeros_like(h) for _ in range(x_seq.size(1) + 1)]
                # Initialize h_seq[0] with the same initial state as training
                h_seq[0][:, 0] = 1.0
                for t in range(x_seq.size(1)):
                    h_seq[t + 1] = encoder(h_seq[t], x_seq[:, t])

                h_rev = h_seq[-1]
                x_correct = [] #binary if reconstruction is correct
                first_faulty = [x_seq.size(1) for _ in range(cfg.batch_size)]
                for t in reversed(range(x_seq.size(1))):
                    correct_token = x_seq[:, t] # ground truth token for timestep t
                    h_recon, logits = decoder(h_rev)
                    h_rev = h_recon
                    pred_token = logits.argmax(dim=-1)
                    is_correct = (pred_token == correct_token)

                    for i in range(cfg.batch_size):
                        if not is_correct[i] and first_faulty[i] == x_seq.size(1):
                            first_faulty[i] = x_seq.size(1) - t  # record first faulty step
                    x_correct.append(is_correct.float())

                x_correct = torch.stack(list(reversed(x_correct)), dim=1)  # shape (B, T)
                correct_token_count = x_correct.sum().item() / cfg.batch_size  # mean number of correct tokens per seq

                # Fill in full length for perfect sequences
                mean_first_error = sum(first_faulty) / len(first_faulty)

                wandb.log({
                    "eval/correct_token_count": correct_token_count,
                    "eval/mean_steps_to_first_error": mean_first_error,
                    "step": global_step
                })
                print(
                    f"\nEpoch {epoch + 1}/{cfg.epochs}, Eval Correct Tokens per Seq: {correct_token_count:.2f}, Mean Steps to First Error: {mean_first_error:.2f}"
                )

if __name__ == "__main__":
    train_model()
