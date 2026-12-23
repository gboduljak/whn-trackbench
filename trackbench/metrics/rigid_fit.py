import numpy as np

MIN_POINTS = 6
VIEW = (-256.0, 512.0)
SCALE = 1.0
DETACHED = 16.0
MAX_ITERATIONS = 50
CONVERGED = 1e-14


def _skew(v):
    out = np.zeros((*v.shape[:-1], 3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


def _rotation(w):
    angle = np.linalg.norm(w)
    k = _skew(w / max(angle, 1e-12))
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def _reproject(projection, rotation, centre, points, targets):
    moved = points @ rotation.T + centre
    homogeneous = moved @ projection[:, :3].T + projection[:, 3]
    return homogeneous[:, :2] / homogeneous[:, 2:] - targets, moved, homogeneous


def _loss(residual, scale):
    squared = (residual ** 2).sum(axis=-1)
    return squared.sum() if scale is None else scale ** 2 * np.log1p(squared / scale ** 2).sum()


def fit_pose(projection, points, targets, rotation, centre, scale=SCALE):
    residual, moved, homogeneous = _reproject(projection, rotation, centre, points, targets)
    loss, damping = _loss(residual, scale), 1e-3
    for _ in range(MAX_ITERATIONS):
        if loss <= CONVERGED * len(points):
            break
        d_pixel = np.zeros((len(points), 2, 3))
        d_pixel[:, 0, 0] = d_pixel[:, 1, 1] = 1 / homogeneous[:, 2]
        d_pixel[:, :, 2] = -(residual + targets) / homogeneous[:, 2:]
        d_moved = d_pixel @ projection[:, :3]
        jacobian = np.concatenate([-d_moved @ _skew(moved - centre), d_moved], axis=2)
        weight = 1.0 if scale is None else (1 / (1 + (residual ** 2).sum(axis=-1) / scale ** 2))[:, None, None]
        weighted = (jacobian * weight).reshape(-1, 6)
        gradient, hessian = weighted.T @ residual.reshape(-1), weighted.T @ jacobian.reshape(-1, 6)
        improved = False
        for _ in range(8):
            try:
                step = -np.linalg.solve(hessian + damping * (np.diag(np.diag(hessian)) + 1e-9 * np.eye(6)), gradient)
            except np.linalg.LinAlgError:
                damping *= 10
                continue
            new_rotation, new_centre = _rotation(step[:3]) @ rotation, centre + step[3:]
            new = _reproject(projection, new_rotation, new_centre, points, targets)
            new_loss = _loss(new[0], scale)
            if np.isfinite(new_loss) and new_loss < loss:
                improved = loss - new_loss > 1e-10 * max(loss, 1e-12)
                rotation, centre, (residual, moved, homogeneous) = new_rotation, new_centre, new
                loss, damping = new_loss, max(damping / 3, 1e-9)
                break
            damping *= 10
        if not improved:
            break
    return rotation, centre


def rigid_fit_residuals(points, tracks, projection, valid=None, scale=SCALE, min_points=MIN_POINTS):
    points, tracks = np.asarray(points, np.float64), np.asarray(tracks, np.float64)
    projection = np.asarray(projection, np.float64)
    centroid = points.mean(axis=0)
    points = points - centroid
    valid = np.ones(tracks.shape[:2], bool) if valid is None else valid
    residuals = np.full(tracks.shape, np.nan)
    homogeneous = projection[:, :3] @ centroid + projection[:, 3]
    depth, image, back_project = homogeneous[2], homogeneous[:2] / homogeneous[2], np.linalg.inv(projection[:, :3])
    rotation, centre = np.eye(3), centroid
    for frame in range(len(tracks)):
        use = valid[frame]
        if use.sum() < min_points:
            continue
        shift = np.median(tracks[frame, use] - tracks[0, use], axis=0)
        shifted = back_project @ (depth * np.append(image + shift, 1) - projection[:, 3])
        best = None
        for start in ((rotation, centre), (np.eye(3), shifted)):
            pose = fit_pose(projection, points[use], tracks[frame, use], *start, scale)
            residual = _reproject(projection, *pose, points[use], tracks[frame, use])[0]
            loss = _loss(residual, scale)
            if best is None or loss < best[0]:
                best = (loss, pose, residual)
        _, (rotation, centre), residuals[frame, use] = best
    return residuals


def distance_summary(residuals):
    distance = np.linalg.norm(residuals[1:], axis=-1)
    distance = distance[~np.isnan(distance)]
    if not distance.size:
        return None
    attached = distance[distance <= DETACHED]
    return distance.mean(), np.median(distance), 1 - attached.size / distance.size, attached.mean() if attached.size else np.nan


def _motion(tracks):
    return np.sqrt((np.diff(tracks, axis=0) ** 2).sum(-1).mean()) if tracks.size else np.nan


def rigid_fit(tracks, ids, points, projection, scale=SCALE, min_points=MIN_POINTS):
    tracks, ids, points = np.asarray(tracks, np.float64), np.asarray(ids), np.asarray(points)
    in_view = ((tracks > VIEW[0]) & (tracks < VIEW[1])).all(axis=-1)
    summaries, is_object = [], []
    left_out, positions = 0, 0
    for obj in np.unique(ids):
        mask = ids == obj
        if mask.sum() < min_points:
            continue
        residuals = rigid_fit_residuals(points[mask], tracks[:, mask], projection, in_view[:, mask], scale, min_points)
        summary = distance_summary(residuals)
        if obj != 0:
            left_out += int(np.isnan(residuals[1:, :, 0]).sum())
            positions += residuals[1:, :, 0].size
        if summary is not None:
            summaries.append(summary)
            is_object.append(obj != 0)
    mean, median, detached, attached = np.array(summaries).reshape(-1, 4).T
    is_object = np.array(is_object, bool)
    return {
        "rigid_fit": mean.mean() if len(mean) else np.nan,
        "rigid_fit_nonbg": mean[is_object].mean() if is_object.any() else np.nan,
        "rigid_fit_median": median[is_object].mean() if is_object.any() else np.nan,
        "rigid_fit_detached": detached[is_object].mean() if is_object.any() else np.nan,
        "rigid_fit_attached": np.nanmean(attached[is_object]) if not np.isnan(attached[is_object]).all() else np.nan,
        "rigid_fit_excluded": left_out / positions if positions else np.nan,
        "background_motion": _motion(tracks[:, ids == 0]),
        "object_motion": _motion(tracks[:, ids > 0]),
    }
