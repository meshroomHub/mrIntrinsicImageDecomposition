__version__ = "1.0"

from meshroom.core import desc
from meshroom.core.utils import VERBOSE_LEVEL
from pyalicevision import parallelization as avpar

from pathlib import Path

class DepthPro2BlockSize(desc.Parallelization):
    def getSizes(self, node):
        import math

        size = node.size
        if node.attribute("blockSize").value:
            nbBlocks = int(math.ceil(float(size) / float(node.attribute("blockSize").value)))
            return node.attribute("blockSize").value, size, nbBlocks
        else:
            return size, size, 1


class DepthPro2(desc.Node):
    """
    This node computes metric depth, from a monocular image using the DepthPro2 deep model from Apple.
    """
    category = "Image Intrinsics"

    gpu = desc.Level.INTENSIVE

    size = avpar.DynamicViewsSize("inputImages")
    parallelization = DepthPro2BlockSize()

    inputs = [
        desc.File(
            name="inputImages",
            label="Input Images",
            description="Filepath of SfMData (.sfm or .abc) containing the filepaths of images to be processed.",
            value="",
        ),
        desc.ChoiceParam(
            name="modelSize",
            label="Model Size",
            description="DepthPro2 model size: s (24M params), b (97M), l (334M), h (872M, best quality).",
            values=["s", "b", "l", "h"],
            value="h",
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
            enabled=lambda node: node.automaticFocalEstimation.value and not Path(node.inputImages.value).is_dir(),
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
            name="saveVisuImages",
            label="Save images for visualization",
            description="Save additional PNG images for depth map.",
            value=False,
        ),
        desc.IntParam(
            name="blockSize",
            label="Block Size",
            value=50,
            description="Sets the number of images to process in one chunk. If set to 0, all images are processed at once.",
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
            description="Output folder containing the normal maps saved as EXR images.",
            value="{nodeCacheFolder}",
        ),
        desc.File(
            name="depthMap",
            label="Depth Map",
            description="Output depth map.",
            semantic="image",
            value="{nodeCacheFolder}/depth_<FILESTEM>.exr",
            enabled=lambda node: node.outputDepth.value,
        ),
        desc.File(
            name="depthMapColor",
            label="Colored Depth Map",
            description="Output colored depth map.",
            semantic="image",
            value="{nodeCacheFolder}/depth_vis_<FILESTEM>.png",
            enabled=lambda node: node.outputDepth.value and node.saveVisuImages.value,
        ),
        desc.File(
            name="Focal",
            label="Estimated Focal In Pixels",
            description="Focal used for the metric depth estimation in a JSON file.",
            value="{nodeCacheFolder}/focal_px_<FILESTEM>.json",
        ),
    ]

    def get_image_paths(self, node):
        input_path = node.inputImages.value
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
        import json
        import os
        import numpy as np

        try:
            chunk.logManager.start(chunk.node.verboseLevel.value)
            if not chunk.node.inputImages.value:
                chunk.logger.warning("No input folder given.")

            self.get_image_paths(chunk.node)
            chunk_image_paths = self.image_paths[chunk.range.start:chunk.range.end]

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # computation
            chunk.logger.info(f"Starting computation on chunk {chunk.range.iteration + 1}/{chunk.range.fullSize // chunk.range.blockSize + int(chunk.range.fullSize != chunk.range.blockSize)}...")

            # Initialize models
            model_name = f"depthpro2-{chunk.node.modelSize.value}"
            chunk.logger.info(f"Loading DepthPro2 model {model_name}...")

            # The FOV estimator is only needed when the focal is estimated by the network
            need_fov = chunk.node.automaticFocalEstimation.value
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
                chunk.logger.warning("GPU has no native bf16 support, using fp16 instead.")
                precision = torch.float16
            model, transform = create_model_and_transforms(config=config, device=device, precision=precision)

            f_px = chunk.node.focalpix.value

            metadata_deep_model = {}
            metadata_deep_model["Meshroom:mrImageIntrinsicsDecomposition:DeepModelName"] = model_name
            metadata_deep_model["Meshroom:mrImageIntrinsicsDecomposition:DeepModelVersion"] = "2026.11.30"

            for idx, _ in enumerate(chunk_image_paths):
                with torch.no_grad():
                    img, h_ori, w_ori, pixelAspectRatio, orientation = image.loadImage(str(chunk_image_paths[idx][0]), applyPAR = True)

                    if chunk.node.automaticFocalEstimation.value:
                        if chunk.node.focalEstimationMode.value == "Metadata" and chunk_image_paths[idx][1] > 0:
                            f_px = chunk_image_paths[idx][1]
                        else:
                            f_px = None

                    f_px_tt = torch.tensor(f_px) if f_px is not None else f_px

                    img_clip = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)

                    prediction = model.infer(transform(img_clip), f_px=f_px_tt)
                    depth = prediction["depth"].float().cpu().numpy().squeeze()

                    focallength_px = None

                    if chunk.node.automaticFocalEstimation.value and \
                        (chunk.node.focalEstimationMode.value == "Full Auto" or Path(chunk.node.inputImages.value).is_dir()):
                        focallength_px = prediction["focallength_px"].detach().cpu().item()
                        fov_x_deg = 360 * np.arctan(w_ori / (2 * focallength_px)) / np.pi
                        metadata_deep_model["Meshroom:mrImageIntrinsicsDecomposition:DepthPro2:focalPix"] = str(focallength_px)
                        metadata_deep_model["Meshroom:mrImageIntrinsicsDecomposition:DepthPro2:fov"] = str(fov_x_deg)
                    else:
                        focallength_px = f_px
                        metadata_deep_model["Meshroom:mrImageIntrinsicsDecomposition:Input:focalPix"] = str(focallength_px)
                        if chunk_image_paths[idx][2] > 0:
                            input_fov = chunk_image_paths[idx][2]
                        else:
                            input_fov = 360 * np.arctan(w_ori / (2 * focallength_px)) / np.pi
                        metadata_deep_model["Meshroom:mrImageIntrinsicsDecomposition:Input:fov"] = str(input_fov)

                    inverse_depth = 1 / depth
                    # Visualize inverse depth instead of depth, clipped to [0.1m;250m] range for better visualization.
                    max_invdepth_vizu = min(inverse_depth.max(), 1 / 0.1)
                    min_invdepth_vizu = max(1 / 250, inverse_depth.min())
                    inverse_depth_normalized = (inverse_depth - min_invdepth_vizu) / (max_invdepth_vizu - min_invdepth_vizu)

                    # Write outputs
                    outputDirPath = Path(chunk.node.output.value)
                    image_stem = Path(chunk_image_paths[idx][0]).stem

                    image_stem = str(image_stem)

                    if focallength_px is not None:
                        focal_file_name = "focal_" + image_stem + ".json"
                        focal_file_path = str(outputDirPath / focal_file_name)
                        with open(focal_file_path, "w") as f:
                            json.dump({
                                "focal_px": float(focallength_px),
                            }, f)

                    vis_file_name = "depth_vis_" + image_stem + ".png"
                    vis_file_path = str(outputDirPath / vis_file_name)
                    depth_file_name = "depth_" + image_stem + ".exr"
                    depth_file_path = str(outputDirPath / depth_file_name)

                    optWrite = avimg.ImageWriteOptions()
                    optWrite.toColorSpace(avimg.EImageColorSpace_NO_CONVERSION)

                    if chunk.node.outputDepth.value:
                        depth_to_write = depth[:, :, np.newaxis]
                        optWrite.exrCompressionMethod(avimg.EImageExrCompression_stringToEnum("DWAA"))
                        optWrite.exrCompressionLevel(45)
                        image.writeImage(depth_file_path, depth_to_write, h_ori, w_ori, orientation, pixelAspectRatio, metadata_deep_model,optWrite)
                    if chunk.node.outputDepth.value and chunk.node.saveVisuImages.value:
                        from matplotlib import pyplot as plt
                        cmap = plt.get_cmap("turbo")
                        colored_depth = cmap(inverse_depth_normalized)[..., :3]
                        image.writeImage(vis_file_path, colored_depth, h_ori, w_ori, orientation, pixelAspectRatio, metadata_deep_model)

            chunk.logger.info("DepthPro2 end")
        finally:
            chunk.logManager.end()


def get_image_paths_list(input_path):
    from pyalicevision import sfmData
    from pyalicevision import sfmDataIO
    from pyalicevision import camera
    from pathlib import Path
    import numpy as np

    image_paths = []

    if Path(input_path).suffix.lower() in [".sfm", ".abc"]:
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
                    image_paths.append((Path(v.getImage().getImagePath()), focal_x_pix, fov_x_deg))

            image_paths.sort(key=lambda x: x[0])
    else:
        raise ValueError(f"Input path '{input_path}' is not a valid SfMData file.")
    return image_paths

