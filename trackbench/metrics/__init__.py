import torch


def low_rankness(tracks, ids, D=5, bgnd=True):
    obj_ids = ids.unique()
    low_rankness = []
    for obj_id in obj_ids:
        if not bgnd and obj_id == 0:
            continue
        mask = ids == obj_id
        t = tracks[:, mask].view(tracks.shape[0], -1)
        U, S, Vh = torch.linalg.svd(t, full_matrices=False)
        S = S[:D].diag()
        U = U[:, :D]
        Vh = Vh[:D, :]
        that = U @ S @ Vh
        low_rankness.append(torch.norm(t - that, p='fro'))
    return torch.stack(low_rankness).mean()


def difference_between_trajectories(tracks1, tracks2, vis):
    vis = vis.clone().float().unsqueeze(-1)
    vis[0, :, :] = 1.
    mse = torch.sum(((tracks1 - tracks2) ** 2).sum(dim=-1, keepdim=True) / vis.sum(dim=0, keepdim=True) * vis, dim=0)
    mse = mse.mean()
    return mse


def difference_between_trajectory_bundles(tracks1s, tracks2s, vis1s):
    n1 = tracks1s.shape[0]
    n2 = tracks2s.shape[0]
    assert n1 == n2, f"{n1} simulated and {n2} generated futures"
    dist = torch.zeros(n1, n2)
    for i in range(n1):
        for j in range(i, n2):
            dist[i, j] = difference_between_trajectories(tracks1s[i], tracks2s[j], vis1s[i])
            dist[j, i] = dist[i, j]
    return dist
