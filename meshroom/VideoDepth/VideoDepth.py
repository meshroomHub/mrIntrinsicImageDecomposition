__version__ = "1.0"

import logging
from pathlib import Path

from meshroom.core import desc
from meshroom.core.utils import VERBOSE_LEVEL
from pyalicevision import parallelization as avpar

logger = logging.getLogger("VideoDepth")

class VideoDepthBlockSize(desc.Parallelization):
    def getSizes(self, node):
        import math

        size = node.size
        # Video mode chunks also process the frames of the windows overlapping their range, see processChunk
        if node.attribute("blockSize").value:
            nbBlocks = int(math.ceil(float(size) / float(node.attribute("blockSize").value)))
            return node.attribute("blockSize").value, size, nbBlocks
        else:
            return size, size, 1


MODEL_PRESETS = {"small": "depthpro2-s", "big": "depthpro2-b", "large": "depthpro2-l", "high": "depthpro2-h"}
RESOLUTION_SCALES = {"Full": 1.0, "Half": 0.5, "Quarter": 0.25}
SFMDATA_EXTENSIONS = (".sfm", ".json", ".abc", ".usd", ".usda", ".usdc")  # as segmentationRDS in mrSegmentation

# Largest window (Image mode counts as 1) fitting in a NORMAL (8GB) and an INTENSIVE (16GB) GPU, for 4K images,
# per (processingResolution, modelSize). From peak memory measured for fp16 and fp32 (precision has little effect).
# Peak GiB, image / video w4 / w8 / w16:
#   Full:    small 4.4/5.8/8.2/11.5 (fp32 >16)  big 7.8/10.8/>16  large 10.4/>16  high >13.5/>16
#   Half:    small 1.3/1.9/2.5/4.9  big 2.3/3.2/4.5/8.6  large 4.7/5.4/6.4/11.2  high 8.1/9.4/12.1/>16
#   Quarter (+ w32): small 0.5/0.7/0.9/1.7/3.2  big 1.1/1.3/1.8/3.0/5.4  large 2.7/2.8/3.0/4.3/7.2  high 6.3/6.2/6.7/8.1/12.8
# Windows above the measured ones (16, or 32 for Quarter) go to EXTREME.
GPU_MAX_WINDOW = {
    ("Full", "small"): (1, 8), ("Full", "big"): (0, 4), ("Full", "large"): (0, 1), ("Full", "high"): (0, 0),
    ("Half", "small"): (16, 16), ("Half", "big"): (8, 16), ("Half", "large"): (8, 16), ("Half", "high"): (0, 8),
    ("Quarter", "small"): (32, 32), ("Quarter", "big"): (32, 32), ("Quarter", "large"): (16, 32), ("Quarter", "high"): (8, 32),
}


def gpu_level(node):
    """GPU level needed for 4K images, see GPU_MAX_WINDOW."""
    window = node.window.value if node.inferenceMode.value == "Video" else 1
    normal, intensive = GPU_MAX_WINDOW[(node.processingResolution.value, node.modelSize.value)]
    if window <= normal:
        return desc.Level.NORMAL
    if window <= intensive:
        return desc.Level.INTENSIVE
    return desc.Level.EXTREME


class VideoDepth(desc.Node):
    """
    This node computes metric depth, from a monocular image using the DepthPro2 deep model from Apple.
    """
    category = "Image Intrinsics"

    gpu = gpu_level

    size = avpar.DynamicViewsSize("input")
    parallelization = VideoDepthBlockSize()

    inputs = [
        desc.File(
            name="input",
            label="SfMData",
            description="Input SfMData (.sfm, .abc, .usd/.usda/.usdc, .json) whose images are processed.",
            value="",
        ),
        desc.ChoiceParam(
            name="modelSize",
            label="Model Size",
            description="DepthPro2 model size: small (24M params), big (97M), large (334M), high (872M, best quality).",
            values=list(MODEL_PRESETS),
            value="high",
            exclusive=True,
        ),
        desc.ChoiceParam(
            name="inferenceMode",
            label="Inference Mode",
            description="Image: each image is processed independently.\n"
                        "Video: images (sorted by name) are processed as a sequence with sliding windows, "
                        "giving temporally consistent depth and a single focal for the whole sequence. "
                        "All images must have the same size.",
            values=["Image", "Video"],
            value="Image",
            exclusive=True,
        ),
        desc.IntParam(
            name="window",
            label="Window",
            description="Video mode: number of frames processed together. Lower it if the GPU runs out of memory.",
            value=16,
            range=(2, 64, 1),
            advanced=True,
            enabled=lambda node: node.inferenceMode.value == "Video",
        ),
        desc.IntParam(
            name="overlap",
            label="Overlap",
            description="Video mode: number of frames shared by consecutive windows (must be lower than Window).",
            value=4,
            range=(0, 63, 1),
            advanced=True,
            enabled=lambda node: node.inferenceMode.value == "Video",
        ),
        desc.ChoiceParam(
            name="processingResolution",
            label="Processing Resolution",
            description="Resolution at which the images are processed: Full, Half (width and height / 2) or "
                        "Quarter (width and height / 4). Lower resolutions need less GPU memory and are faster, "
                        "the depth maps are upscaled back to the original resolution before saving.",
            values=list(RESOLUTION_SCALES),
            value="Full",
            exclusive=True,
        ),
        desc.ChoiceParam(
            name="precision",
            label="Precision",
            description="Autocast precision used inside the deep model (bf16 and fp16 are much faster than fp32).",
            values=["bf16", "fp16", "fp32"],
            value="bf16",
            exclusive=True,
            advanced=True,
        ),
        desc.BoolParam(
            name="automaticFocalEstimation",
            label="Automatic Focal Estimation",
            description="If this option is enabled, the Depth model will estimate the focal in pixels.",
            value=True,
        ),
        desc.ChoiceParam(
            name="focalEstimationMode",
            label="Focal Estimation Mode",
            description="Select how focal is estimated. If 'Full Auto' is selected, it is estimated by the deep Network.",
            values=["Full Auto", "Metadata"],
            value="Full Auto",
            exclusive=True,
            enabled=lambda node: node.automaticFocalEstimation.value,
        ),
        desc.FloatParam(
            name="focalpix",
            label="Focal In Pixels",
            value=50.0,
            description="Focal value given in pixels.",
            range=(1.0, 10000.0, 1.0),
            enabled=lambda node: not node.automaticFocalEstimation.value,
        ),
        desc.BoolParam(
            name="outputDepth",
            label="Output Depth Map",
            description="If this option is enabled, a depth map is generated.",
            value=True,
        ),
        desc.BoolParam(
            name="outputZDepth",
            label="Output Z Depth Map",
            description="Also save the depth along the camera Z axis (the depth map is the distance along the ray, as AliceVision). "
                        "Use it in tools expecting a Z depth, e.g. Nuke DepthToPoints. "
                        "It is saved in the depth.Z layer, with the source image in RGB (values and color space as the source) and the camera space normals "
                        "(OpenGL: x right, y up, z backward), computed from the Z depth, in the N layer.",
            value=False,
            enabled=lambda node: node.outputDepth.value,
        ),
        desc.BoolParam(
            name="saveVisuImages",
            label="Save images for visualization",
            description="Save additional PNG images for depth map.",
            value=False,
        ),
        desc.BoolParam(
            name="outputPointCloud",
            label="Output Point Cloud",
            description="Save the depth map as a colored point cloud (.abc, 1 pixel out of 4 in each direction, sky removed), "
                        "displayed as points in the 3D viewer.",
            value=False,
            enabled=lambda node: node.outputDepth.value,
        ),
        desc.FloatParam(
            name="pointCloudMaxDistance",
            label="Point Cloud Max Distance",
            description="Points farther than this distance (in meters, along the ray) are removed from the point cloud. "
                        "The depth map is not affected.",
            value=1000.0,
            range=(1.0, 10000.0, 1.0),
            enabled=lambda node: node.outputDepth.value and node.outputPointCloud.value,
        ),
        desc.FloatParam(
            name="pointCloudMaxDepthJump",
            label="Point Cloud Max Depth Jump",
            description="Points whose distance differs from one of their 4 neighboring points by more than this ratio of their distance "
                        "are removed from the point cloud. It removes the flying pixels at depth edges. The depth map is not affected.",
            value=0.05,
            range=(0.0, 1.0, 0.01),
            enabled=lambda node: node.outputDepth.value and node.outputPointCloud.value,
        ),
        desc.IntParam(
            name="blockSize",
            label="Block Size",
            value=50,
            description="Sets the number of images to process in one chunk. If set to 0, all images are processed at once.\n"
                        "Video mode: the result does not depend on it, but each chunk also processes up to Window - 1 frames "
                        "before and after its images and loads the model: use large blocks (e.g. 10 x Window).",
            range=(0, 1000, 1),
        ),
        desc.ChoiceParam(
            name="verboseLevel",
            label="Verbose Level",
            description="Verbosity level (fatal, error, warning, info, debug, trace).",
            values=VERBOSE_LEVEL,
            value="info",
        ),
    ]

    outputs = [
        desc.File(
            name="output",
            label="Output Folder",
            description="Output folder, with a subfolder per output (depth, depthZ, visu, pointCloud, focal).",
            value="{nodeCacheFolder}",
        ),
        desc.File(
            name="depthMap",
            label="Depth Map",
            description="Output depth map.",
            semantic="image",
            value="{nodeCacheFolder}/depth/depth_<FILESTEM>.exr",
            enabled=lambda node: node.outputDepth.value,
        ),
        desc.File(
            name="depthMapZ",
            label="Z Depth Map",
            description="Output depth map along the camera Z axis, in its depth.Z layer, with the source image in RGB and the camera space normals (OpenGL) in its N layer.",
            semantic="image",
            value="{nodeCacheFolder}/depthZ/depthZ_<FILESTEM>.exr",
            enabled=lambda node: node.outputDepth.value and node.outputZDepth.value,
        ),
        desc.File(
            name="depthMapColor",
            label="Colored Depth Map",
            description="Output colored depth map.",
            semantic="image",
            value="{nodeCacheFolder}/visu/depth_vis_<FILESTEM>.png",
            enabled=lambda node: node.outputDepth.value and node.saveVisuImages.value,
        ),
        desc.File(
            name="pointCloud",
            label="Point Cloud",
            description="Output colored point cloud.",
            value="{nodeCacheFolder}/pointCloud/pointCloud_<FILESTEM>.abc",
            enabled=lambda node: node.outputDepth.value and node.outputPointCloud.value,
        ),
        desc.File(
            name="Focal",
            label="Estimated Focal In Pixels",
            description="Focal used for the metric depth estimation in a JSON file.",
            value="{nodeCacheFolder}/focal/focal_<FILESTEM>.json",
        ),
        desc.File(
            name="outputSfMData",
            label="SfMData",
            description="Input SfMData with the focal used for the depth estimation of each view.",
            value="{nodeCacheFolder}/sfmData.sfm",
        ),
    ]

    def postprocess(self, node):
        import json

        # The chunks only write a focal JSON per image: gather them once every chunk is done
        focals = {}
        for image_path in get_image_paths_list(node.input.value):
            with open(output_file(node.Focal, image_path[0].stem)) as f:
                focals[image_path[5]] = json.load(f)["focal_px"]
        save_sfm_with_focals(node.input.value, focals, node.outputSfMData.value)

    def get_image_paths(self, node):
        input_path = node.input.value
        image_paths = get_image_paths_list(input_path)
        if len(image_paths) == 0:
            raise FileNotFoundError(f"No image files found in {input_path}.")
        self.image_paths = image_paths

    def processChunk(self, chunk):
        from dataclasses import replace
        from depth_pro_2 import PRESETS, create_model_and_transforms

        from pyalicevision import image as avimg

        import torch
        from img_proc import image
        import itertools
        import json
        import os
        import numpy as np
        import OpenImageIO as oiio

        def resize(array, w, h, filtername=""):
            """Resize a (H, W, C) float array with OIIO."""
            buf = oiio.ImageBufAlgo.resize(oiio.ImageBuf(np.ascontiguousarray(array, dtype=np.float32)), filtername=filtername,
                                           roi=oiio.ROI(0, w, 0, h, 0, 1, 0, array.shape[2]))
            return buf.get_pixels(format=oiio.FLOAT)

        try:
            logger.setLevel(chunk.node.verboseLevel.value.upper())
            if not chunk.node.input.value:
                logger.warning("No input SfMData given.")

            self.get_image_paths(chunk.node)
            chunk_image_paths = self.image_paths[chunk.range.start:chunk.range.end]
            video = chunk.node.inferenceMode.value == "Video"
            window, overlap = chunk.node.window.value, chunk.node.overlap.value
            if video and overlap >= window:
                raise ValueError("Overlap must be lower than Window.")
            # Video mode: the windows start every stride frames from the first frame of the sequence, and a frame is the
            # cross-fade of the windows holding it only. The chunk starts at the first window holding its first frame
            # (identical result to a single chunk), and stops once its last frame is out.
            stride = window - overlap
            context_start = max(0, -(-(chunk.range.start - window + 1) // stride) * stride) if video else chunk.range.start
            nb_frames = len(self.image_paths)
            if video and chunk.range.end > nb_frames - window:
                # The last window is pulled back over the last Window frames: start early enough to hold them
                context_start = min(context_start, max(0, nb_frames - window) // stride * stride)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # computation
            logger.info(f"Starting computation on chunk {chunk.range.iteration + 1}/{chunk.range.fullSize // chunk.range.blockSize + int(chunk.range.fullSize != chunk.range.blockSize)}...")

            # Initialize models
            model_name = MODEL_PRESETS[chunk.node.modelSize.value]
            logger.info(f"Loading DepthPro2 model {model_name}...")

            def input_focal(image_path):
                """Focal in pixels given to the network, None to let it estimate the focal."""
                if not chunk.node.automaticFocalEstimation.value:
                    return chunk.node.focalpix.value
                if chunk.node.focalEstimationMode.value == "Metadata" and image_path[1] > 0:
                    return image_path[1]
                return None

            # The FOV estimator is only needed when the focal is estimated by the network (in Video mode, from the first image)
            need_fov = any(input_focal(p) is None for p in (self.image_paths[:1] if video else chunk_image_paths))
            models_path = os.environ["DEPTHPRO2_MODELS_PATH"]
            local = lambda uri: os.path.join(models_path, os.path.basename(uri))
            preset = PRESETS[model_name]
            config = replace(
                preset,
                checkpoint_uri=local(preset.checkpoint_uri),
                fov_checkpoint_uri=local(preset.fov_checkpoint_uri) if need_fov else None,
            )
            precision = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[chunk.node.precision.value]
            # Without native bf16 (e.g. Turing), attention falls back to a kernel needing >20GB at 4K
            if precision == torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
                logger.warning("GPU has no native bf16 support, using fp16 instead.")
                precision = torch.float16
            model, transform = create_model_and_transforms(config=config, device=device, precision=precision)

            metadata_deep_model = {}
            metadata_deep_model["Meshroom:mrImageIntrinsicsDecomposition:DeepModelName"] = model_name
            metadata_deep_model["Meshroom:mrImageIntrinsicsDecomposition:DeepModelVersion"] = "2026.11.30"

            # Focals are in pixels of the full resolution image; the network sees them multiplied by scale
            scale = RESOLUTION_SCALES[chunk.node.processingResolution.value]
            net_focal = lambda f: None if f is None else f * scale
            point_cloud = chunk.node.outputDepth.value and chunk.node.outputPointCloud.value
            if point_cloud:
                from pyalicevision import sfmData, sfmDataIO
                point_cloud_data = sfmData.SfMData()
                if not sfmDataIO.load(point_cloud_data, chunk.node.input.value, sfmDataIO.VIEWS | sfmDataIO.INTRINSICS | sfmDataIO.EXTRINSICS):
                    raise RuntimeError(f"Cannot load {chunk.node.input.value}.")
            # Filled lazily by frames(): the video stream yields its predictions with a delay
            frame_infos = []

            def frames(image_paths, frame_infos):
                for image_path in image_paths:
                    img, h_ori, w_ori, par, orientation = image.loadImage(str(image_path[0]), applyPAR=True)
                    if video and frame_infos and img.shape != frame_infos[0][5]:
                        raise ValueError(f"Video mode needs images of the same size: {image_path[0]} is {img.shape[:2]}, "
                                         f"{frame_infos[0][0][0]} is {frame_infos[0][5][:2]}.")
                    frame_infos.append((image_path, h_ori, w_ori, par, orientation, img.shape))
                    if scale != 1.0:
                        img = resize(img, round(img.shape[1] * scale), round(img.shape[0] * scale))
                    yield transform((np.clip(img, 0.0, 1.0) * 255).astype(np.uint8))

            if video:
                # One focal for the whole sequence: from the first image, or estimated over the first window of the sequence
                # (as infer_video does, but the same for every chunk)
                sequence_f_px = input_focal(self.image_paths[0])
                sequence_net_f_px = net_focal(sequence_f_px)
                if sequence_net_f_px is None:
                    with torch.no_grad():
                        sequence_net_f_px = model.fov.focal_length_px(torch.stack(list(frames(self.image_paths[:window], []))))
                logger.info(f"Video mode: {len(chunk_image_paths)} frames (from frame {context_start} for the overlapping windows), "
                            f"window {window}, overlap {overlap}.")
                predictions = model.infer_video(frames(self.image_paths[context_start:], frame_infos), window=window, overlap=overlap,
                                                f_px=sequence_net_f_px, mode="buffered")
            else:
                predictions = (model.infer(x, f_px=net_focal(input_focal(frame_infos[-1][0]))) for x in frames(chunk_image_paths, frame_infos))
            first, last = chunk.range.start - context_start, chunk.range.end - context_start

            with torch.no_grad():
                # islice: no prediction requested after the last frame of the chunk, so no window computed for nothing
                for idx, prediction in enumerate(itertools.islice(predictions, last)):
                    if idx < first:  # frames of the previous chunk, only there for the windows overlapping this chunk
                        continue
                    image_path, h_ori, w_ori, pixelAspectRatio, orientation, full_shape = frame_infos[idx]
                    f_px = sequence_f_px if video else input_focal(image_path)
                    # Per image copy: the focal keys differ whether the focal is estimated or given
                    metadata = dict(metadata_deep_model)

                    if f_px is None:
                        focallength_px = float(prediction["focallength_px"]) / scale
                        fov_x_deg = 360 * np.arctan(w_ori / (2 * focallength_px)) / np.pi
                        metadata["Meshroom:mrImageIntrinsicsDecomposition:DepthPro2:focalPix"] = str(focallength_px)
                        metadata["Meshroom:mrImageIntrinsicsDecomposition:DepthPro2:fov"] = str(fov_x_deg)
                    else:
                        focallength_px = f_px
                        metadata["Meshroom:mrImageIntrinsicsDecomposition:Input:focalPix"] = str(focallength_px)
                        if image_path[2] > 0:
                            input_fov = image_path[2]
                        else:
                            input_fov = 360 * np.arctan(w_ori / (2 * focallength_px)) / np.pi
                        metadata["Meshroom:mrImageIntrinsicsDecomposition:Input:fov"] = str(input_fov)

                    if scale != 1.0:
                        # Upscale the focal-normalized inverse depth (finite, resolution independent, 0 in the sky),
                        # not the depth which is infinite in the sky
                        full_h, full_w = full_shape[:2]
                        # triangle (bilinear) filter: no ringing, so no negative inverse depth at the sky edges
                        inv_full = resize(prediction["inverse_depth"].float().cpu().numpy()[:, :, np.newaxis], full_w, full_h, "triangle")[:, :, 0]
                        with np.errstate(divide="ignore"):
                            depth = focallength_px / (full_w * inv_full)
                    else:
                        depth = prediction["depth"].float().cpu().numpy().squeeze()

                    with np.errstate(divide="ignore"):
                        inverse_depth = 1 / depth
                    # Visualize inverse depth instead of depth, clipped to [0.1m;250m] range for better visualization.
                    max_invdepth_vizu = min(inverse_depth.max(), 1 / 0.1)
                    min_invdepth_vizu = max(1 / 250, inverse_depth.min())
                    inverse_depth_normalized = (inverse_depth - min_invdepth_vizu) / (max_invdepth_vizu - min_invdepth_vizu)

                    # Write outputs
                    image_stem = Path(image_path[0]).stem

                    if focallength_px is not None:
                        with open(output_file(chunk.node.Focal, image_stem), "w") as f:
                            json.dump({
                                "focal_px": float(focallength_px),
                            }, f)

                    optWrite = avimg.ImageWriteOptions()
                    optWrite.toColorSpace(avimg.EImageColorSpace_NO_CONVERSION)

                    if chunk.node.outputDepth.value:
                        # z-depth to distance along the ray, as AliceVision depth maps (principal point at the image center)
                        h, w = depth.shape
                        x, y = np.meshgrid((np.arange(w) - w / 2) / focallength_px, (np.arange(h) - h / 2) / focallength_px)
                        depth_to_write = (depth * np.sqrt(x * x + y * y + 1))[:, :, np.newaxis]
                        optWrite.exrCompressionMethod(avimg.EImageExrCompression_stringToEnum("ZIP"))  # lossless: DWAA creates inf speckles in the sky (inf depth clamped to half max) and ~2% errors
                        depth_file_path = output_file(chunk.node.depthMap, image_stem)
                        image.writeImage(depth_file_path, depth_to_write, h_ori, w_ori, orientation, pixelAspectRatio, metadata, optWrite)
                        if chunk.node.outputZDepth.value:
                            from img_proc.point_cloud import z_normals
                            z_file_path = output_file(chunk.node.depthMapZ, image_stem)
                            image.writeImage(z_file_path, depth[:, :, np.newaxis],
                                             h_ori, w_ori, orientation, pixelAspectRatio, metadata, optWrite)
                            # Rewrite as RGB source image + depth.Z + N normals, in the raw frame read back: no vector rotation for the orientation
                            # shortcut: same focal on both axes of the raw frame (wrong for PAR != 1), as the iCam below
                            file = oiio.ImageInput.open(z_file_path)
                            spec = file.spec()
                            z_pixels = file.read_image(format=oiio.FLOAT)
                            file.close()
                            normals = z_normals(z_pixels[:, :, 0], focallength_px)
                            # The source values as they are (no conversion, no clipping), tagged with the source color space below
                            rgb = image.loadImage(str(image_path[0]), applyOrientation=False, clipLow=float("-inf"), clipHigh=float("inf"),
                                                  colorSpace=avimg.EImageColorSpace_NO_CONVERSION)[0]
                            if rgb.shape[:2] != z_pixels.shape[:2]:
                                raise ValueError(f"{image_path[0]} is {rgb.shape[:2]}, its Z depth map is {z_pixels.shape[:2]}.")
                            color_attributes = ("chromaticities", "oiio:ColorSpace", "AliceVision:ColorSpace")
                            for name in color_attributes:
                                spec.erase_attribute(name)  # "linear" from the depth write, wrong for the RGB
                            source = oiio.ImageInput.open(str(image_path[0]))
                            for attribute in source.spec().extra_attribs:
                                if attribute.name in color_attributes:
                                    spec.attribute(attribute.name, attribute.type, attribute.value)
                            source.close()
                            spec.nchannels = 7
                            spec.channelnames = ("R", "G", "B", "depth.Z", "N.X", "N.Y", "N.Z")
                            spec.alpha_channel = -1
                            spec.z_channel = 3
                            spec.set_format(oiio.FLOAT)
                            # Half for RGB and normals halves the file; the depth stays float (inf sky, precision far away)
                            spec.channelformats = (oiio.TypeHalf,) * 3 + (oiio.TypeFloat,) + (oiio.TypeHalf,) * 3
                            updated = oiio.ImageOutput.create(z_file_path)
                            updated.open(z_file_path, spec)
                            updated.write_image(np.concatenate([rgb, z_pixels[:, :, :1], normals], axis=2).astype(np.float32))
                            updated.close()
                        # writeImage only takes string metadata: add the typed pose attributes by rewriting the file
                        file = oiio.ImageInput.open(depth_file_path)
                        spec = file.spec()
                        pixels = file.read_image()
                        file.close()
                        spec.attribute("AliceVision:downscale", 1)
                        # Back-project with the focal used for the z-depth to ray conversion above, not the SfMData one
                        ph, pw = pixels.shape[:2]
                        K = np.array([[focallength_px, 0, pw / 2], [0, focallength_px, ph / 2], [0, 0, 1]])
                        iCam = np.reshape(image_path[4], (3, 3)) @ np.linalg.inv(K)
                        spec.attribute("AliceVision:CArr", oiio.TypeVector, image_path[3])
                        spec.attribute("AliceVision:iCamArr", oiio.TypeMatrix33, tuple(float(m) for m in iCam.flatten()))
                        updated = oiio.ImageOutput.create(depth_file_path)
                        updated.open(depth_file_path, spec)
                        updated.write_image(pixels)
                        updated.close()
                        if point_cloud:
                            save_point_cloud(point_cloud_data, image_path, iCam, pixels, chunk.node.pointCloudMaxDistance.value,
                                             chunk.node.pointCloudMaxDepthJump.value, output_file(chunk.node.pointCloud, image_stem))
                    if chunk.node.outputDepth.value and chunk.node.saveVisuImages.value:
                        from matplotlib import pyplot as plt
                        cmap = plt.get_cmap("turbo")
                        colored_depth = cmap(inverse_depth_normalized)[..., :3]
                        image.writeImage(output_file(chunk.node.depthMapColor, image_stem), colored_depth, h_ori, w_ori, orientation, pixelAspectRatio, metadata)

            logger.info("VideoDepth end")
        finally:
            torch.cuda.empty_cache()


def output_file(attribute, stem):
    """Path of the output attribute for an image, its folder created."""
    path = Path(attribute.value.replace("<FILESTEM>", stem))
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def save_point_cloud(data, image_path, iCam, distance, max_distance, max_depth_jump, output_path):
    """
    Save the depth map as the colored landmarks of data in an .abc file.
    iCam: (3, 3) inverse camera matrix (rotation^T * K^-1) used to back-project the depth map.
    distance: (H, W, 1) distance along the ray, as read from the depth EXR (raw image frame, no orientation, no PAR).
    """
    from pyalicevision import sfmData, geometry
    from img_proc.point_cloud import point_cloud, save_landmarks
    import numpy as np

    points, colors = point_cloud(image_path[0], image_path[3], iCam, distance, max_distance, max_depth_jump)
    view = data.getView(image_path[5])
    add_pose = not data.existsPose(view)
    if add_pose:
        # Identity pose, as used for the depth map metadata
        data.setAbsolutePose(view.getPoseId(), sfmData.CameraPose(geometry.Pose3(np.eye(3), np.zeros(3))))
    try:
        save_landmarks(data, points, colors, output_path)
    finally:
        if add_pose:
            # data is reused for the next frames: keep only the pose of the current view
            del data.getPoses()[view.getPoseId()]


def save_sfm_with_focals(input_path, focals, output_path):
    """
    Save the input SfMData with the focal used for each view.
    focals: {view id: focal in pixels of the image width}. Views sharing an intrinsic but with different focals
    (Image mode with estimated focals) get their own copy of the intrinsic.
    """
    from pyalicevision import sfmData, sfmDataIO, camera

    data, source = sfmData.SfMData(), sfmData.SfMData()  # source: intrinsics as in the input, to copy and compare
    if not sfmDataIO.load(data, input_path, sfmDataIO.ALL) or not sfmDataIO.load(source, input_path, sfmDataIO.INTRINSICS):
        raise RuntimeError(f"Cannot load {input_path}.")
    intrinsics = data.getIntrinsics()
    next_id = max(intrinsics.keys()) + 1
    new_ids = {}  # (input intrinsic id, focal) -> output intrinsic id
    for view_id, focal in focals.items():
        view = data.getView(view_id)
        key = (view.getIntrinsicId(), focal)
        if key not in new_ids:
            intrinsic_id = key[0]
            if any(k[0] == intrinsic_id for k in new_ids):
                intrinsic_id, next_id = next_id, next_id + 1
                intrinsics[intrinsic_id] = source.getIntrinsicSharedPtr(key[0]).clone()
            intrinsic = camera.IntrinsicScaleOffset.cast(data.getIntrinsicSharedPtr(intrinsic_id))
            focal_mm = focal * intrinsic.sensorWidth() / intrinsic.w()
            # Same focal as the input (Metadata mode): keep the intrinsic as is, e.g. calibrated
            input_focal_mm = camera.IntrinsicScaleOffset.cast(source.getIntrinsicSharedPtr(key[0])).getFocalLength()
            if abs(input_focal_mm - focal_mm) > 1e-6 * focal_mm:
                intrinsic.setFocalLength(focal_mm, intrinsic.getPixelAspectRatio())
                intrinsic.setInitialFocalLength(focal_mm, intrinsic.getPixelAspectRatio())
                intrinsic.setInitializationMode(camera.EInitMode_ESTIMATED)
            new_ids[key] = intrinsic_id
        view.setIntrinsicId(new_ids[key])
    if not sfmDataIO.save(data, output_path, sfmDataIO.ALL):
        raise RuntimeError(f"Cannot save {output_path}.")


def get_image_paths_list(input_path):
    from pyalicevision import sfmData
    from pyalicevision import sfmDataIO
    from pyalicevision import camera
    from pathlib import Path
    import numpy as np

    image_paths = []

    if Path(input_path).suffix.lower() in SFMDATA_EXTENSIONS:
        if Path(input_path).exists():
            dataAV = sfmData.SfMData()
            if sfmDataIO.load(dataAV, input_path, sfmDataIO.ALL):
                views = dataAV.getViews()
                for id, v in views.items():
                    intrinsicId = v.getIntrinsicId()
                    intrinsic = dataAV.getIntrinsic(intrinsicId)
                    scaleOffset = camera.IntrinsicScaleOffset.cast(intrinsic)
                    focalLength = scaleOffset.getFocalLength()
                    sensorWidth = scaleOffset.sensorWidth()
                    focal_x_pix = focalLength * float(scaleOffset.w()) / sensorWidth
                    fov_x_deg = 2 * 180 * np.arctan(sensorWidth / ( 2 * focalLength)) / np.pi

                    # Camera center and rotation^T, used by the Meshroom 3D viewer to display the depth map
                    # (the inverse camera matrix is built with the focal used by DepthPro2, not the intrinsic one)
                    # Without pose (e.g. CameraInit output), identity pose: the depth map is shown in its own camera frame
                    center, rotation = np.zeros(3), np.eye(3)
                    if dataAV.existsPose(v):
                        poseTransform = dataAV.getAbsolutePose(v.getPoseId()).getTransform()
                        center, rotation = poseTransform.center(), poseTransform.rotation()
                    CArr = tuple(float(c) for c in np.asarray(center).flatten())
                    RtArr = tuple(float(m) for m in np.transpose(rotation).flatten())

                    image_paths.append((Path(v.getImage().getImagePath()), focal_x_pix, fov_x_deg, CArr, RtArr, v.getViewId()))

            image_paths.sort(key=lambda x: x[0])
    else:
        raise ValueError(f"Input path '{input_path}' is not a valid SfMData file ({', '.join(SFMDATA_EXTENSIONS)}).")
    return image_paths

