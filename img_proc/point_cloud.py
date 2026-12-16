"""Colored point clouds from depth maps, saved as the landmarks of an SfMData (.abc), displayed by the Meshroom 3D viewer."""
import numpy as np

POINT_CLOUD_STEP = 4  # 1 pixel out of 4 in each direction: ~600k points for a 4K image


def point_cloud(image_file, center, iCam, distance, max_distance, max_depth_jump, step=POINT_CLOUD_STEP):
    """
    Back-project a depth map: (points (N, 3), colors (N, 3) in [0, 255]).
    center, iCam: camera center and (3, 3) inverse camera matrix (rotation^T * K^-1).
    distance: (H, W, 1) distance along the ray, as read from the depth EXR (raw image frame, no orientation, no PAR).
    """
    from img_proc import image

    h, w = distance.shape[:2]
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    d = distance[::step, ::step, 0].astype(np.float64)
    # Flying pixels at depth edges: largest relative jump to the 4 neighboring points (the sky jumps to inf or to the half max)
    pad = np.pad(d, 1, mode="edge")
    neighbors = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
    with np.errstate(invalid="ignore", divide="ignore"):
        jump = np.max(np.abs(neighbors - d) / d, axis=0)
    # max_distance also removes the infinite sky, clamped to the half max by the storage
    valid = np.isfinite(d) & (d > 0) & (d <= max_distance) & (jump <= max_depth_jump)
    xs, ys, d = xs[valid], ys[valid], d[valid]

    # Same back-projection as the 3D viewer for depth maps: C + normalize(iCam * p) * distance
    rays = np.stack([xs, ys, np.ones_like(xs)], axis=1).astype(np.float64) @ np.asarray(iCam).T
    points = np.asarray(center) + rays / np.linalg.norm(rays, axis=1, keepdims=True) * d[:, np.newaxis]

    img = image.loadImage(str(image_file), applyOrientation=False)[0]  # sRGB in [0, 1], raw frame as the EXR
    if img.shape[:2] != (h, w):
        raise ValueError(f"Point cloud: {image_file} is {img.shape[:2]}, its depth map is {(h, w)}.")
    return points, img[ys, xs].astype(np.float64) * 255.0


def z_normals(z, focal):
    """
    Camera-space normals (OpenGL: x right, y up, z backward), (H, W, 3) float32, 0 where undefined (sky).
    z: (H, W) depth along the camera Z axis, raw frame as the EXR; focal in pixels, principal point at the image center.
    """
    h, w = z.shape
    z = z.astype(np.float64)
    u, v = np.meshgrid((np.arange(w) - w / 2) / focal, (np.arange(h) - h / 2) / focal)
    with np.errstate(invalid="ignore"):  # inf sky
        points = np.stack([u * z, v * z, z], axis=-1)  # OpenCV camera frame
        dv, du = np.gradient(points, axis=(0, 1))
        n = np.cross(du, dv)
        n *= -np.sign(np.sum(n * points, axis=-1, keepdims=True))  # face the camera
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
    n[~np.all(np.isfinite(n), axis=-1)] = 0
    return (n * [1, -1, -1]).astype(np.float32)


def save_landmarks(data, points, colors, output_path):
    """Replace the landmarks of data by the colored points and save it with its views, intrinsics and poses."""
    from pyalicevision import sfmData, sfmDataIO

    landmarks = data.getLandmarks()
    landmarks.clear()
    for i in range(len(points)):
        landmark = sfmData.Landmark()
        landmark.setX(points[i])
        landmark.setRgbVec3(colors[i])
        landmarks[i] = landmark
    if not sfmDataIO.save(data, output_path, sfmDataIO.ALL):
        raise RuntimeError(f"Cannot save {output_path}.")
