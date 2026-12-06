"""The paper's five-layer network (Rumelhart, Hinton & Williams, 1986) at any width,
and its training loop."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FiveLayer(nn.Module):
    """one-hot person   -> person code (e units)   \\
                                                     -> central (w units) -> decode (e units) -> score per person
       one-hot relation -> relation code (e units) /
    The paper uses e = 6, w = 12. "width" is w, with e = w // 2. Sigmoid hidden units, as in the paper.
    """

    def __init__(self, n_people, n_rel, width=12):
        super().__init__()
        e = max(width // 2, 1)
        self.enc_p = nn.Linear(n_people, e)
        self.enc_r = nn.Linear(n_rel, e)
        self.central = nn.Linear(2 * e, width)
        self.decode = nn.Linear(width, e)
        self.out = nn.Linear(e, n_people)
        self.n_people, self.n_rel = n_people, n_rel
        for m in self.modules():                      # paper: small uniform initial weights
            if isinstance(m, nn.Linear):
                nn.init.uniform_(m.weight, -0.3, 0.3)
                nn.init.uniform_(m.bias, -0.3, 0.3)

    def person_code(self, P):
        return torch.sigmoid(self.enc_p(F.one_hot(P, self.n_people).float()))

    def hidden(self, P, R):
        hp = self.person_code(P)
        hr = torch.sigmoid(self.enc_r(F.one_hot(R, self.n_rel).float()))
        return torch.sigmoid(self.central(torch.cat([hp, hr], 1)))

    def forward(self, P, R):
        return self.out(torch.sigmoid(self.decode(self.hidden(P, R))))


def train(model, P, R, Y, l2=0.0, epochs=3000, optimizer="adam", lr=None):
    """Full-batch training. Loss = binary cross-entropy summed over people, averaged over
    queries, plus l2 * sum(w^2) over weight matrices (not biases).
    optimizer "adam" (lr 0.01) or "sgd" = the paper's gradient descent with momentum 0.9 (lr 0.5).
    Returns the final training loss without the penalty."""
    P, R = torch.as_tensor(P, dtype=torch.long), torch.as_tensor(R, dtype=torch.long)
    Y = torch.as_tensor(Y, dtype=torch.float32)
    weights = [p for p in model.parameters() if p.dim() > 1]
    if optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr or 0.01)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr or 0.5, momentum=0.9)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(P, R), Y, reduction="sum") / len(Y)
        total = loss + l2 * sum((w ** 2).sum() for w in weights) if l2 else loss
        total.backward()
        opt.step()
    return loss.item()


@torch.no_grad()
def scores(model, P, R):
    P, R = torch.as_tensor(P, dtype=torch.long), torch.as_tensor(R, dtype=torch.long)
    return torch.sigmoid(model(P, R)).numpy()


def fits_training_set(S, Y):
    """Paper-style success: every correct output > 0.5 and every wrong output < 0.5."""
    Y = Y.astype(bool)
    return bool(((S > 0.5) == Y).all())
