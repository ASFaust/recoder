import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.l1 = nn.Linear(input_dim, 512)
        self.g_l1 = nn.Linear(input_dim, 512)
        self.l2 = nn.Linear(512, output_dim)
        self.g_l2 = nn.Linear(512, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        h1 = self.l1(x)
        g1 = self.sigmoid(self.g_l1(x))
        h1_g = h1 * g1
        h2 = self.l2(h1_g)
        g2 = self.sigmoid(self.g_l2(h1_g))
        return h2 * g2

def chunk_normalize(h, k):
    # h: (..., n), k chunks. n must be divisible by k.
    *batch, n = h.shape
    h = h.view(*batch, k, n // k)
    h = F.normalize(h, dim=-1)
    return h.view(*batch, n)

class Encoder(nn.Module):
    def __init__(self, state_dim, n_chunks):
        super().__init__()
        self.net = MLP(state_dim + 256, state_dim)
        self.n_chunks = n_chunks

    def forward(self, h_t, x_t):
        x_onehot = F.one_hot(x_t, num_classes=256).float()
        inp = torch.cat([h_t, x_onehot], dim=-1)
        #delta = self.net(inp)
        #next_state = h_t + delta
        next_state = self.net(inp)  # predict next state directly, without residual connection
        next_state = chunk_normalize(next_state, k=self.n_chunks) # ensure unit norm in chunks
        return next_state


class Decoder(nn.Module):
    def __init__(self, state_dim, n_chunks):
        super().__init__()
        self.delta_net = MLP(state_dim, state_dim)
        self.x_net = MLP(state_dim, 256)
        self.n_chunks = n_chunks

    def forward(self, next_state):
        #delta = self.delta_net(next_state)
        logits = self.x_net(next_state)
        #prev_state = next_state - delta
        prev_state = self.delta_net(next_state)  # predict previous state directly, without residual connection
        prev_state = chunk_normalize(prev_state, k=self.n_chunks) # ensure unit norm in chunks
        return prev_state, logits

