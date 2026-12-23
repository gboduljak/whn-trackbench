import numpy as np
from scipy import linalg
"""Adapted (modified) from https://github.com/ljh0v0/FMD-frechet-motion-distance and https://github.com/mseitzer/pytorch-fid, both under the Apache License, Version 2.0.

Code apapted from https://github.com/bioinf-jku/TTUR to use PyTorch instead
of Tensorflow

Copyright 2018 Institute of Bioinformatics, JKU Linz

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

   http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-5):

    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)

    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, \
        'Training and test mean vectors have different lengths'
    assert sigma1.shape == sigma2.shape, \
        'Training and test covariances have different dimensions'

    diff = mu1 - mu2

    offset = np.eye(sigma1.shape[0]) * eps
    covmean, _ = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset), disp=False)
    if not np.isfinite(covmean).all():
        msg = ('fid calculation produces singular product; '
               'adding %s to diagonal of cov estimates') % eps
        print(msg)
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError('Imaginary component {}'.format(m))
        covmean = covmean.real

    tr_covmean = np.trace(covmean)
    return (diff.dot(diff) + np.trace(sigma1)
            + np.trace(sigma2) - 2 * tr_covmean)

def calculate_activation_statistics(v):
    B = v.shape[0]
    act = v.reshape(B, -1)
    mu = np.mean(act, axis=0)
    sigma = np.cov(act, rowvar=False)
    return mu, sigma

def calculate_fd_given_vectors(feat1, feat2):
    m1, s1 = calculate_activation_statistics(feat1)
    m2, s2 = calculate_activation_statistics(feat2)
    fvmd_value = calculate_frechet_distance(m1, s1, m2, s2)

    return fvmd_value

def cut_subcube(vectors: np.ndarray, cell_size: int = 5, cube_frames: int = 4):
    B, S, H, W, _ = vectors.shape
    MH = H // cell_size
    MW = W // cell_size
    MS = S // cube_frames
    vectors = vectors[:, :MS * cube_frames, :MH * cell_size, :MW * cell_size, :]
    vectors = vectors.reshape(B, MS, cube_frames, MH, cell_size, MW, cell_size, 2)
    vectors = vectors.transpose(0, 1, 3, 5, 2, 4, 6, 7)
    vectors = (vectors.reshape(-1, cube_frames, cell_size, cell_size, 2))
    return vectors, MS, MH, MW

def count_subcube_hist(vector_cell: np.ndarray, angle_bins: int = 8, magnitude_bins: int = 256) -> np.ndarray:
    HOG_hist = np.zeros(angle_bins)
    S,H,W,_ = vector_cell.shape
    angle_list = np.arctan2(vector_cell[:,:,:,0],vector_cell[:,:,:,1])
    angle_bin_list = (angle_list + np.pi) // (2 * np.pi / angle_bins)
    angle_bin_list = np.clip(angle_bin_list, 0, angle_bins - 1)

    magnitude_list = np.linalg.norm(vector_cell, axis=3)
    magnitude_list = np.clip(magnitude_list, 0, magnitude_bins - 1)
    magnitude_list = magnitude_list + 1
    magnitude_list = np.log2(magnitude_list)
    magnitude_list = np.clip(magnitude_list, 0, int(np.log2(magnitude_bins)))
    magnitude_list = np.ceil(magnitude_list)
    magnitude_list = magnitude_list / np.log2(magnitude_bins)
    for s in range(S):
        for i in range(H):
            for j in range(W):
                HOG_hist[int(angle_bin_list[s,i,j])] += magnitude_list[s,i,j]

    return HOG_hist


def count_subcube_hist_vectorised(vector_cell: np.ndarray, angle_bins: int = 8, magnitude_bins: int = 256) -> np.ndarray:
    B,S,H,W,_ = vector_cell.shape
    HOG_hist = np.zeros((B, angle_bins))
    angle_list = np.arctan2(vector_cell[..., 0],vector_cell[..., 1])
    angle_bin_list = (angle_list + np.pi) // (2 * np.pi / angle_bins)
    angle_bin_list = np.clip(angle_bin_list, 0, angle_bins - 1).astype(np.int32)

    magnitude_list = np.linalg.norm(vector_cell, axis=-1)
    magnitude_list = np.clip(magnitude_list, 0, magnitude_bins - 1)
    magnitude_list = magnitude_list + 1
    magnitude_list = np.log2(magnitude_list)
    magnitude_list = np.clip(magnitude_list, 0, int(np.log2(magnitude_bins)))
    magnitude_list = np.ceil(magnitude_list)
    magnitude_list = magnitude_list / np.log2(magnitude_bins)

    Brange = np.arange(B)
    for s in range(S):
        for i in range(H):
            for j in range(W):
                HOG_hist[Brange, angle_bin_list[:, s,i,j]] += magnitude_list[:, s,i,j]

    return HOG_hist

def calc_hist_spatial(vectors: np.ndarray, cell_size: int = 5, angle_bins: int = 8, cube_frames: int = 4, vectorised: bool = True) -> np.ndarray:
    B, S, H, W, C = vectors.shape
    vectors = vectors.reshape(B, S, H, W, 2)

    vectors, MS, MH, MW = cut_subcube(vectors, cell_size, cube_frames)
    if not vectorised:
        histos = []
        for i in range(vectors.shape[0]):
            histos.append(count_subcube_hist(vectors[i], angle_bins))
        histos = np.stack(histos, axis=0)
    else:
        histos = count_subcube_hist_vectorised(vectors, angle_bins)
    histos = histos.reshape(B, MS, MH, MW, angle_bins)
    return histos

def to_feats(traj: np.ndarray, cell_size: int = 5, angle_bins: int = 8, cube_frames: int = 4, vectorised: bool = True):
    B, T, H, W, C = traj.shape
    velo_traj = traj[:, 1:] - traj[:, :-1]
    acc_traj = velo_traj[:, 1:] - velo_traj[:, :-1]
    velo_traj = np.concatenate([np.zeros_like(velo_traj[:, :1]), velo_traj], axis=1)
    acc_traj = np.concatenate([np.zeros_like(acc_traj[:, :1]), np.zeros_like(acc_traj[:, :1]), acc_traj], axis=1)
    v_hist = calc_hist_spatial(velo_traj, cell_size, angle_bins, cube_frames, vectorised).reshape(B, -1)
    a_hist = calc_hist_spatial(acc_traj, cell_size, angle_bins, cube_frames, vectorised).reshape(B, -1)
    return np.concatenate((v_hist, a_hist), axis=1)


def fvmd(gen_traj, gt_traj, cell_size: int = 5, angle_bins: int = 8, cube_frames: int = 4, vectorised: bool = True):
    B, T, H, W, C = gen_traj.shape
    gt_hist = to_feats(gt_traj, cell_size, angle_bins, cube_frames, vectorised)
    gen_hist = to_feats(gen_traj, cell_size, angle_bins, cube_frames, vectorised)

    fvmd_value = calculate_fd_given_vectors(gt_hist, gen_hist)
    return fvmd_value