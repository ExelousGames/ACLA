# Racing-image region and boundary segmentation

This local Python workflow uses Labelme to draw region polygons and left/right
boundary polylines, then trains Ultralytics YOLO instance segmentation on them.
Run commands from `acla_ai_training/`.

## Install

Labelme and Ultralytics are included in the training workspace's common
requirements. All three training Docker builds also include a virtual desktop
and noVNC for browser access. From the repository root, rebuild and recreate the
training container so the dependencies and browser port are available:

```bash
docker compose --env-file .dev.env --env-file .env.secrets \
  -f docker-compose.dev.yaml -f docker-compose.cpu.yaml up -d --build --no-deps ai_training
```

Use your existing NVIDIA or AMD override instead of `docker-compose.cpu.yaml`
when applicable. A container restart alone does not install dependencies or add
the port mapping.

For annotation outside Docker, install Labelme in a desktop Python 3.11+ environment:

```bash
python -m pip install -r training/image_segmentation/requirements-labelme.txt
```

Labelme is a Qt desktop application. The launcher automatically serves it through
noVNC on Linux when no display is set; local desktop sessions open a normal
window. `--browser` forces noVNC even when a display is set. Labelme 6 is used for
Python 3.11 compatibility; the launcher uses its command-line interface.

## Draw polygons and boundary polylines

Put screenshots or extracted video frames in a folder with any number of nested
subfolders. The training launcher mixes individual annotated images from all
folders before splitting them into training and validation samples.

```text
storage/annotation_images/
  session_a/frame_001.png
  session_b/frame_001.png
```

Launch Labelme in the training container:

```bash
docker exec -it acla_ai_training_c python3 /app/scripts/open_labelme.py
```

Open [Labelme in your browser](http://localhost:6080/vnc.html?autoconnect=true&resize=remote),
then click **Open Dir** to choose a folder. The file picker browses the container:
host `acla_ai_training/storage/...` is `/app/storage/...`. Bind-mount other host
folders before selecting them. Saved annotation JSON files persist beside the
images in the mounted folder.

Close Labelme or press Ctrl+C in the terminal to stop its virtual desktop and
browser server. Closing the browser tab only disconnects the viewer. Run one
Labelme browser session per container. It uses port 6080 independently of the
Streamlit UI on 8501. The unauthenticated desktop is published only on
`127.0.0.1`; keep that host binding. For a remote Docker host, forward port 6080
over SSH (`ssh -L 6080:127.0.0.1:6080 user@docker-host`).

You can also pass a parent folder directly. Labelme scans all its nested session
folders recursively and shows the images in one file list:

```bash
docker exec -it acla_ai_training_c python3 /app/scripts/open_labelme.py \
  /app/storage/annotation_images
```

On a local desktop, run
`python scripts/open_labelme.py [path/to/images]` from `acla_ai_training/`.

To review only annotated images, enable **View > Show Annotated Images Only**, or
start with `python scripts/open_labelme.py path/to/images --annotated-only`.
The file list and next/previous navigation include only images with saved Labelme
`.json` files, including saved empty annotations. Position `.position.json` files
do not count. Disable the toggle to show all images again.

In Labelme, press **Ctrl+N** (Create Polygons), click along the region boundary,
and double-click to finish. Choose a label, then **Ctrl+S** to save. Use **D** / **A**
for the next / previous image. JSON annotations are saved beside the images.

For frames from `prepare_position_dataset.py`, enable **View > Position Context**
to open a separate floating top-down map window. It follows the current image and
reads the adjacent `.position.json` files in frame order, showing the **centerline**,
**reference lap**, and **driver trajectory** with dots at the current frame.
The default range is **100 prepared frames before and after**; change **Frames
before / after** in the map window to adjust it. Only the current session and video
folder are included. Invalid or unavailable neighboring frames leave gaps in the
paths; an image without position data clears the map.

The **Axes** selector defaults to **X / Z**; choose the horizontal plane matching
your saved coordinate convention. These are world-coordinate paths, independent
of the image's camera perspective. The map never adds annotation shapes or changes
the position files. Close it or toggle **View > Position Context** to hide it;
Labelme remembers its window visibility and layout between launches.

Click **Custom Annotate** in the toolbar (or **Edit > Custom Annotate**) to add
polygons for the current image using the newest segmentation ONNX model uploaded
to the backend. Each click compares the latest model ID, size, and SHA-256 with
the local cache before downloading. Matching weights are reused; missing or
corrupt weights are downloaded, verified, and cached under
`storage/image_segmentation/backend_models/`. Training
must have uploaded a model first. This uses the same backend URL and AI service
credentials as training uploads; for a local desktop, also set
`PYTHONPATH=../acla_ai_service` so the shared backend client can be imported.
Local installations need Ultralytics, ONNX Runtime, and Labelme. Republish an older
`.pt` backend model with the `upload` command below to export it as ONNX.

Click **YOLO26x Annotate** in the same toolbar or Edit menu to use pretrained
`yolo26x-seg.pt` without the backend. It checks for local weights in
`storage/image_segmentation/pretrained/`, the current working directory, and
Ultralytics' configured weights directory before downloading to the pretrained
cache. Subsequent clicks reuse the loaded model. Detected regions are added as
polygons labeled `other`; YOLO's class names are not assigned. Select a generated
polygon and use **Edit Label** to relabel it as needed before exporting or
training. Regions can be saved and reopened to finish labeling later.
This pretrained model does not know custom track regions; use **Custom Annotate**
for those.

Generated contours are simplified with Douglas-Peucker using a two-pixel
tolerance to reduce the number of editable points. If that would collapse a
small or thin region, only collinear points are removed.

Existing shapes are preserved, and predictions are added as one undoable edit.
Review the generated polygons with **Edit Shapes**; the normal auto-save setting
also applies to generated annotations. A custom model's labels must be present
in the editor's labels file (use `--labels` when needed). Legacy left/right curb,
grass, fence, sand, forest, and buildings predictions use their merged label when
the directional label is absent. The default editor maps legacy `dash line`
and `racing track white line` predictions to `white line`. It also uses `white line`
for left/right variants of outfield asphalt road, racing track white line, and
pit lane. Legacy `track`, `pit lane`, and
`Outfield asphalt road` predictions use `asphalt road`.
The editor maps legacy `destoryable` predictions to `fence` by default.
Backend or prediction errors leave the current annotations unchanged.

For an open polyline, press **Ctrl+L**, click along the line, then double-click to
finish and choose its label. Polylines use Labelme's default display style.
Polygons remain region annotations.

To initialize a polygon from a centerline, choose **Polygon from Polyline**
(**Ctrl+Shift+L**), click along the centerline, and double-click to finish. Bends
are rounded locally, with multiple vertices along the inner and outer edges to
preserve the stroke width. Redundant vertices are removed to keep the outline
easy to edit. Move the generated vertices independently with
**Edit Shapes**. Set the total width with **Edit > Set Polyline Polygon Width…**
(default **12 image pixels**, independent of zoom). Rounding is limited by the
adjacent segment lengths, and the polygon is clipped to the image edges.
Consecutive duplicate points are ignored. Choose the label as usual; the saved
annotation is a polygon.

To fix overlapping vertices, select one visible shape and choose **Separate
Overlaps** on the left. Set **Overlap radius** on the top toolbar (default
**30 image pixels**), then click or drag over the vertices. Each covered vertex
inside another checked region moves just outside the nearest clear edge.
Uncheck regions in the **Annotation List** to ignore them. The brush moves
existing vertices only, so it leaves crossings between vertices alone.
**Ctrl+Z** undoes one stroke. Press **Esc** or choose **Edit Shapes** to exit.

LabelMe loads the [road-surface](label_layers/road-surface.json) and
[driving-use](label_layers/driving-use.json) label definitions. Each JSON declares
its `layer` name and ordered `labels` list. Each model assigns class IDs from zero
using its own layer's order.

### Road surface

| ID | Label | Region |
| --- | --- | --- |
| 0 | asphalt road | Track surface, pit lanes, and outfield asphalt roads |
| 1 | curb | Full curb regions, including reasonably inferred parts hidden by cars or car packs |
| 2 | runoff | Runoff areas |
| 3 | grass | Full grass regions, including reasonably inferred parts hidden by cars or car packs |
| 4 | car | One polygon per visible car |
| 5 | other | Other regions you explicitly want the model to identify |
| 6 | fence | Fences and destroyable objects, including reasonably inferred parts hidden by cars or car packs |
| 7 | car pack | Regions annotated as a pack of cars |
| 8 | dust | Visible dust |
| 9 | sand | Full sand regions, including reasonably inferred parts hidden by cars or car packs |
| 10 | sky | Full sky regions, including reasonably inferred parts hidden by cars or car packs |
| 11 | car interior | Visible car interior regions |
| 12 | white line | Solid and dashed white markings, including reasonably inferred parts hidden by cars or car packs |
| 13 | forest | Visible forest regions |
| 14 | buildings | Visible building regions |
| 15 | overhead truss structure | Visible overhead truss structures |
| 16 | back mirror | Back mirror regions |
| 17 | wrong way sign | Wrong-way signs |

### Driving use

| ID | Label | Region |
| --- | --- | --- |
| 0 | alternative road | Driving use of a secondary route |
| 1 | directly drivable | Driving use of the current route |

Use `asphalt road` for the surface and add a driving-use polygon where the route
is known. The surface and driving-use polygons can cover the same pixels,
including an identical outline. Treat the two driving-use labels as distinct
routes, with the boundary at the visible split or merge.

Curb, grass, fence, sand, forest, and buildings use the same class on either side.
Use `white line` for solid and dashed white markings and the former left/right variants
of outfield asphalt road and pit lane. Merging these labels changes later class
IDs. Prepare a new dataset before training with the merged labels. Existing
trained models retain their original class IDs.

For the track surface within `asphalt road` and for `grass`, `fence`, `curb`, `sand`,
`sky`, and `white line`, trace the continuous outer boundaries, including portions
behind a `car` or `car pack` where the region's continuation is reasonably clear.
Do not cut holes or split these polygons around cars or car packs. In amodal
segmentation, each mask describes the region's extent, including occupied areas.
For the track surface, this also applies to other foreground objects. Annotate cars and car packs
separately; their polygons may overlap these region polygons. Use nearby video
frames to resolve uncertain boundaries when possible, and avoid inventing hidden
turns or edges without supporting evidence.

For pit lanes, outfield asphalt roads, and the other region classes, trace visible
boundaries and draw disconnected visible pieces as separate polygons. Annotate all instances of the chosen classes in each
image. Unannotated pixels are background; `other` is an explicit class, not an
automatic background label. Each shape becomes a separate instance. Holes and
Labelme group IDs are not merged. Use polygons for regions; rectangles and AI mask
shapes are not supported by this exporter.

Apply this policy consistently to training and validation images. Review existing
visible-only annotations of these regions and prepare a new dataset after revising them;
training does not automatically fill missing sections in the source polygons.

To add regions such as gravel or barriers, copy `label_layers/`, append the
labels to the appropriate JSON, and pass `--labels path/to/label_layers` to
`annotate`, `prepare`, or `train-labelme`. A single layer JSON also works with
`--labels`. Set `"primary": true` on the main layer when using a directory with
multiple layers. Preserve the class order for existing datasets and models.
Keep the original images alongside their JSON files (image bytes are not embedded).

## Split and start training

Run the companion launcher with an explicit annotation directory in the training container:

```bash
docker exec -it acla_ai_training_c python3 /app/scripts/train_labelme.py /app/storage/annotation_images
```

Or run it locally from `acla_ai_training/`:

```bash
python scripts/train_labelme.py storage/annotation_images
```

The annotation directory is required on every run, including when reusing a saved
split. On the first run it recursively finds Labelme JSON annotations under the
selected directory, shuffles all images together with seed 42, and assigns
80% to training and 20% to validation. Folder boundaries do not affect the split.
Only annotated images are included; metadata JSON and images without annotations
are skipped. An explicitly saved annotation with no shapes is a background sample.
At least two annotated images are required, with at least one in each split.

The sample lists are saved in `storage/image_segmentation/split.json` as `train`
and `val` arrays of annotation paths relative to the recorded source folder.
Each annotation points to its original image through Labelme's `imagePath`.
The source path is relative to the split file so the same lists work on the host
and through the `/app` Docker mount. Later runs load these exact lists; they do
not reshuffle or automatically add new images. Missing or invalid listed samples
stop preparation instead of silently changing the dataset.

Supply a different source, validation fraction, or seed when creating a split:

```bash
python scripts/train_labelme.py storage/my_annotations \
  --split-file storage/image_segmentation/my_split.json \
  --val-fraction 0.2 --seed 42 --device 0 --epochs 100 --batch 8
```

Use `--rebuild-split` to replace the saved lists with a new split of all current
annotations, including newly annotated images. This can change previous sample
assignments. The selected directory must match the saved source unless you use
`--rebuild-split` or choose another `--split-file`.
`--val-fraction` and `--seed` apply only when creating or rebuilding a split.
Use `--prepare-only` to save the lists and export the dataset without training.

Each run validates and exports exactly the listed samples to a new
`storage/image_segmentation/dataset_*/yolo/` directory, then passes its `data.yaml`
to the existing trainer. Fresh exports include annotation edits and avoid stale
images or label caches. Earlier exports are retained; with `--split-file`, exports
are placed beside that file. Training options below also apply to this launcher,
along with `--labels` and `--polyline-width` from dataset preparation.

## Prepare the dataset

If you already maintain separate training and validation folders, you can still
prepare them explicitly instead of using the automatic split launcher:

```bash
python -m training.image_segmentation prepare \
  --train storage/image_segmentation/annotations/train \
  --val storage/image_segmentation/annotations/val \
  --polyline-width 8 \
  --output storage/image_segmentation/yolo
```

This recursively reads annotated images, validates labels, shape geometry and
image dimensions, then copies images and writes normalized YOLO polygon labels.
YOLO segmentation cannot train directly on open lines, so the exporter strokes
each polyline into a narrow polygon, clipped to the image. It does not close the
path across its endpoints or fill the track between boundaries. `--polyline-width`
sets the stroke thickness in original-image pixels (default 8, minimum 2). Increase
it for high-resolution images if the boundaries become too thin after resizing to
the training `--imgsz`. Repeated points are allowed if at least two distinct pixel
positions remain. Boundaries may cross, touch, retrace themselves, or form loops.
The exporter preserves enclosed gaps in the stroke mask and keeps each boundary
as one instance; no splitting or stroke-width adjustment is needed for intersections.

The trained model predicts separate left/right boundary **masks**, not ordered
polyline points. Source JSON keeps the original editable polylines. Prepare a new
dataset and retrain to learn these classes; existing checkpoints do not gain them
by changing the labels file.

Images without JSON are skipped; an explicitly saved JSON with no shapes becomes
a background example. Both splits must contain annotations. Repeated references
to the same source image are rejected, but copied/near-identical frames must still
be kept in the same split by the dataset author.

The result contains `data.yaml`, `images/train`, `images/val`, `labels/train`, and
`labels/val`. Session subfolders are preserved. Source images/annotations are not
modified. An existing output directory is refused; choose a new output path when
preparing a revised dataset. Relative paths in `data.yaml` work on both the host
and its `/app` Docker mount.

The main `data.yaml` uses the primary layer's classes and lists the exported
layers in `segmentationLayers`. Each companion with annotated frames has its own
`<layer>/data.yaml`, with `segmentationLayer` identifying the output. Companion
datasets use the same split assignments and include frames explicitly annotated
with a class from that layer. Each exported layer needs frames in both splits.

## Train

Both `train` and `train-labelme` default to pretrained YOLO26 nano segmentation
(`yolo26n-seg.pt`). YOLO26 requires Ultralytics 8.4 or newer; rebuild an older
training container or update its training dependencies before running.

In the training Python environment:

```bash
python -m training.image_segmentation train \
  --data storage/image_segmentation/yolo/data.yaml \
  --model yolo26n-seg.pt --epochs 100 --imgsz 768 --batch 8 --device cpu
```

Or use the rebuilt training container (GPU 0):

```bash
docker exec -it acla_ai_training_c python -m training.image_segmentation train \
  --data /app/storage/image_segmentation/yolo/data.yaml \
  --model yolo26n-seg.pt --epochs 100 --imgsz 768 --batch 8 --device 0
```

The default is the first configured NVIDIA/ROCm GPU (`--device 0`); select
`--device cpu` for CPU training or `--device mps` for Apple Silicon.
Pretrained weights download on first use to
`storage/image_segmentation/pretrained/`, independent of the working directory. Supply a local
segmentation checkpoint to avoid that download, or `--model yolo26n-seg.yaml`
to initialize without pretrained weights.

The trainer sets `overlap_mask=False` for all classes so region, car, and car pack
masks remain separate, preserving annotated regions beneath cars and car packs in
the training targets. Ultralytics' default merges masks with smaller masks on top,
which can remove those hidden regions.
Keep this setting when training or validating these annotations outside this CLI.

When a dataset contains labels ending in ` left` or ` right`, or the custom
`left_boundary` or `right_boundary` labels, the trainer also
sets `fliplr=0`, `flipud=0`, and `copy_paste=0` to preserve side labels. Horizontal
flips otherwise mirror the regions without swapping their class IDs. For custom
`left_boundary` or `right_boundary` datasets, it also uses `mask_ratio=1` to avoid
further downsampling thin mask targets after resizing the input image; this uses
more mask memory. Preserve these settings when training side-specific datasets
outside this CLI.

Each validation pass prints the full box and mask metric header separately from
the progress bar, so narrow terminals wrap the labels instead of cutting them off.

Checkpoints and metrics go under `storage/image_segmentation/runs/train*/`, including
`weights/best.pt` and `weights/last.pt`. `--project` and `--name` change the run
location. In Docker these defaults live under `/app/storage/image_segmentation/`
and persist in the host's `acla_ai_training/storage/image_segmentation/` directory.
After successful training, both `train` and `train-labelme` (including
`scripts/train_labelme.py`) export each trained model's `best.pt` to `best.onnx`
and upload the ONNX graphs to `POST /ai-model/ultralytics`. If there is no best
checkpoint, `last.pt` is exported to `last.onnx` instead. Exports use ONNX opset 17,
fixed batch size 1, and the training image size, with raw segmentation outputs.
Local checkpoints and ONNX exports are preserved; `.pt` files are never uploaded.
Use `--upload-name track-segments` to set the backend model name
(default: `track-segments`), or `--no-upload` to
train offline without exporting or publishing.

For each companion dataset, both commands train a model under a directory named
by its layer, such as `driving-use/` under the primary run. Each run records its
own `segmentationLayer` and all trained `segmentationLayers` in `segmentation.json`.
Those fields also appear in the exported ONNX graph and backend model metadata.
Publication uploads companion models first and links them from the primary
record. **Custom Annotate** loads the linked models and adds their polygons to the
same image. To republish the run, pass the primary checkpoint to `upload`.

## Predict signed position differences from images

`train-position` trains `position_model_v2`, a pretrained ResNet-18 encoder with
spatial ConvLSTM memory. It combines learned image features with reference-lap XYZ,
world orientation, normalized lap position, and one-hot encoded game
and map names. Reference-lap XYZ is looked up during preparation at the frame's
normalized lap position. The output is exactly three signed values:

```text
reference_delta_xyz = inverse_world_rotation @ (reference_lap_xyz(s) - driver_xyz)
```

Targets use car-local **X right, Y forward, Z up**, keeping the source coordinate
units. Preparation uses `Physics_heading`, `Physics_pitch`, and `Physics_roll`
in radians to invert the car's world rotation directly in the corrected world
XYZ frame (Z up). The body-to-world matrix is `Rz(heading) Rx(pitch) Ry(roll)`;
world-offset row vectors multiply by this matrix, then negate ACC's left-positive
local X to obtain right/forward/up offsets.
All three angles must be finite; missing rotation is an error.
Normalized position `s` is a lookup key and a model input in `[0, 1]`.
Reference-lap and driver XYZ must use the same world frame and scale before
subtraction. This preparation currently supports ACC only: iRacing sessions are
skipped because their recorded position and heading fields use different frames.

Driver XYZ is used during preparation to construct training labels. World orientation
is also a required model input, supplied as heading, pitch, roll in radians.
Each image's `.position.json` contains its filename, session ID, reference coordinates,
game, map name, normalized lap position, `orientation`, local targets, and `coordinate_frame: car_local`.
It also retains `driver_position` for the annotation map and optional training
density selection; driver coordinates are never passed to the model.
The model receives the image, one reference-lap XYZ triple, world orientation, and encoded context;
targets provide supervision and error metrics. Inference requires the same inputs.
Prepared files may still contain centerline coordinates and targets for compatibility
with the preparation workflow. Training ignores those rows; files with only the
reference-lap row are also accepted. Centerline data is not an inference input or output.
Reference lookup uses linear interpolation, including across the start/finish seam when needed;
missing axes and invalid or missing reference curves fail instead of becoming
zero coordinates.

The image encoder starts from ImageNet ResNet-18 weights and retains spatial
features through a small ConvLSTM. By default, it reads four frames together with
standardized reference coordinates, orientation, and context, in chronological
order. A 4×4 pooling grid and MLP combine the final spatial memory with the
current reference coordinates, orientation, and context to predict signed offsets.
The encoder stays frozen while the channel projection, memory, and regression head train; no segmentation
model or segmentation labels are used. The architecture and initialization details
are described under **Train and predict** below.
Reference inputs are standardized using training-set statistics. Lap progress
stays in `[0, 1]`; game and map names use separate one-hot vectors. Sorted category
vocabularies are built from the prepared dataset and saved in each checkpoint.
The context order is normalized position, game vector, then map-name vector.
Orientation is a separate three-angle input. Inside the model, sine/cosine
encoding produces six features without a discontinuity at the angle wrap.
Inference reuses the saved order and rejects names absent from the vocabulary.
Outputs stay in raw coordinate units, with an unconstrained linear output layer.
Training uses mean component Smooth L1 between predicted and target XYZ offsets.
Before letterboxing, each training-frame load has a 50% chance of HUD
CoarseDropout. It selects 1-9 of the nine annotated HUD panels and fully covers
each with either a random solid RGB color or random pixel noise (equal chance).
Panel bounds are normalized from the 1252 x 720 annotation and scaled to the
source frame. Original and newly obscured frames are mixed during training;
reference inputs, orientation, context, and XYZ targets stay unchanged. Validation and
inference always use original frames.
Image preparation then letterboxes the entire frame;
there are no flips, crops, mosaics, or other geometric training augmentations
that would invalidate its position target.

### Align frames to telemetry

Run the preparation command without arguments for step-by-step choices of
sessions, sampling, and alignment. It downloads the selected sessions
without splitting them, extracts images and aligns telemetry in memory, and
uses the backend reference-lap model and centerline maps to prepare numeric inputs
and targets:

```bash
python scripts/prepare_position_dataset.py
```

In **Step 2: Frame sampling**, enter a fixed interval in seconds (such as `0.5`)
or a range (such as `0.5 - 1.5`) for a new uniform random interval between each
sampled frame. Press Enter for all frames. Preparation uses the interactive menu
only; command-line options are not supported.

This creates `frame_000000.jpg` and `frame_000000.position.json` together in each
session's `frames/video_000/` folder. The position file holds that image's reference
XYZ, game, map name, normalized lap position, and precomputed offsets. Training
discovers these files recursively from the input folder; preparation creates no aggregate `positions.json` index or
`position-data` directory. No telemetry or reference snapshots are written to the
trainer output, and no per-image telemetry files are saved.
Sessions with existing local folders are
skipped without downloading or processing them; only new sessions enter the output.
The [workspace guide](../../README.md#prepare-images-telemetry-and-position-references)
describes session selection, backend configuration, alignment offsets, and
coordinate extraction.

Once preparation succeeds, open each reported `annotation_directories` folder
with `python scripts/open_labelme.py PATH`. Save Labelme JSON beside the images.
Pass the folder containing the image/position pairs to `train-position` below.
The position trainer reads images, reference XYZ, orientation, game/map context, lap progress, and
prepared targets. It does not read source telemetry or Labelme polygons; its
image features are learned directly from the position targets.

For other images, prepare both reference XYZ inputs and signed offset targets
synchronized to each image. Provide at least two sessions for each game/map;
a single map is sufficient. Save each position file
beside its image, using the same stem with `.position.json`, for example
`frame_000120.position.json`:

```json
{
  "session_id": "session-a",
  "image": "frame_000120.jpg",
  "game": "acc",
  "map_name": "Spa-Francorchamps",
  "normalized_position": 0.25,
  "orientation": [0, 0, 0],
  "references": [[0.2, 0.0, 0.5], [0.25, 0.0, 0.5]],
  "coordinate_frame": "car_local",
  "target_definition": "diag(-1, 1, 1) @ inverse_world_rotation @ (reference_position - current_position)",
  "driver_position": [0.13, -0.02, 0.41],
  "target": [[-0.07, 0.02, 0.09], [-0.12, 0.02, 0.09]]
}
```

Folder input discovers `.position.json` files recursively and groups their frames
by session for a split balanced by frame count within each game/map; Labelme annotations are ignored. The image
filename is relative to its position file, so these pairs can be moved together. A dataset index instead
contains sessions with `id` and `frames`, where each frame has a `position_file`
path relative to the index. Inline frame data and preset session `split`
assignments are rejected; regenerate these datasets with the preparation command.

Each `references` and `target` array must have shape `(2, 3)` and finite values.
Row 0 is the reference lap; row 1 is the centerline. Targets are the corresponding
reference-minus-driver vectors rotated into ACC local coordinates, with the
left-positive local X negated to produce right/forward/up
(the example above has zero rotation). The world-space target is no longer saved.
The trainer does no reference lookup or target calculation. `game` and `map_name`
must be nonempty strings and `normalized_position` must be finite and in `[0, 1]`.
Files without `coordinate_frame: car_local` or finite `orientation: [heading, pitch, roll]`
must be regenerated. Existing checkpoints without orientation must be retrained. Preparation skips
existing session folders, so move the affected folders out of the download cache
before selecting those sessions again; preserve any annotations you need.

Existing ACC local datasets prepared with negative heading/pitch/roll need only
the lateral sign migration. The command validates all files, backs up the original
JSON files, then negates target X for both reference and centerline and records
the corrected `target_definition`. It preserves images, annotations, references,
driver coordinates, and target Y/Z. Repeated runs skip corrected files. Older
rotation conventions must be regenerated first.

```bash
python scripts/migrate_position_targets.py storage/session_downloads
python scripts/migrate_position_targets.py storage/session_downloads --apply \
  --backup storage/backups/position-targets-left-positive.tar.gz
```

Training rejects files without the corrected definition. Start a fresh training
run after migration and publish its ONNX export; existing checkpoints and models
retain their old output convention.

During preparation, reference selection requires an exact track/car/grip bucket
in the active top-lap store. Circuit maps must match `source_track_key`; display
names are not used for matching. Centerline points come from `samples.middle_line`.
After selection, model inputs `game` and `map_name` come from the map detail's
`game` and `circuit_name`; lap progress comes from aligned telemetry's
`Graphics_normalized_car_position`.
Both curves need at least two distinct normalized positions, all three axes, and
adequately sampled complete laps. When running outside Docker, expose the shared
service package with `PYTHONPATH=../acla_ai_service` as for other training commands.

### Train and predict

Train the pretrained ResNet-18/ConvLSTM model with the v2 entrypoint:

```bash
python scripts/train_position_v2.py \
  --manifest storage/session_downloads \
  --output storage/image_segmentation/position-runs/run-1 \
  --epochs 100 --imgsz 768 --batch 8 --device 0
```

In the training container, use
`docker exec -it acla_ai_training_c python3 /app/scripts/train_position_v2.py`
with the same arguments. The script forwards to
`python -m training.image_segmentation train-position-v2`.

To train the original CNN/GRU from scratch, use `scripts/train_position.py`
or `python -m training.image_segmentation train-position` with the same options.
Both entrypoints share dataset preparation, splitting, sampling, metrics, and export.

The v2 command trains `position_model_v2`, defined in
`position_model_v2.py`. It freezes a
[pretrained ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
(`IMAGENET1K_V1`) without its global pooling or classifier. Its spatial feature
maps (512 channels at 1/32 resolution) are projected to 64 channels, then passed
through a 32-channel ConvLSTM. Each step also receives the reference XYZ, context,
and sine/cosine orientation, broadcast across the feature map. Only the final
hidden map is pooled to 4x4 and fed to a small regression head with the final
frame's auxiliary inputs. Only the channel projection, ConvLSTM, and head parameters are trained
with the existing Smooth L1 loss and Adam optimizer at `1e-4`.

ImageNet RGB normalization is inside the model and ONNX graph, so callers keep
using full letterboxed RGB frames scaled to `[0, 1]`. Every ResNet parameter stays
fixed, including BatchNorm scale and bias. The encoder remains in evaluation mode
throughout training, so BatchNorm running statistics and batch counters stay fixed too.
The first run downloads torchvision's pretrained weights into the PyTorch cache
unless already present. Saved checkpoints contain all weights; loading or exporting
them does not download anything. The original CNN/GRU architecture remains in
`position_model.py`, and its existing checkpoints can still be loaded and exported.

Use a new output directory; every v2 run starts from the pretrained encoder and a
new temporal/regression head, while the original model starts from scratch. The first GPU
is the default if `--device` is omitted; use `--device cpu` for CPU training.
Without density filtering, training assigns whole sessions
from each `(game, map_name)` to validation, targeting `--val-fraction 0.2` of that
map's frames using `--seed 42` by default. It chooses the closest achievable frame
count, accounting for unequal session sizes; equally balanced session choices
are randomized by the seed. The rest go to training, so every map appears in both
sets. Each set receives at least one session per map; maps with fewer than two
sessions are rejected. Sessions must each belong to one game/map. Frames from the
same session never cross splits, and all frames are retained by default. An exact target
fraction may be impossible with whole sessions. Images from all maps and sessions are shuffled
within each split. Temporal windows are assembled in chronological order before
training batches are reshuffled each epoch.
The training and validation maps are printed before the first epoch.
The run's `split.json` records the seed, target frame fraction, sequence length, map lists, and image paths.
Prepared position files and the dataset index are not changed.

Both scripts can reduce redundant endpoints while retaining sparse pose
coverage. For example (radii use the prepared world-coordinate units):

```sh
python scripts/train_position.py --manifest storage/session_downloads \
  --output position-runs/density-1 \
  --density-position-radius 0.5 --density-orientation-deg 5
python scripts/train_position_v2.py --manifest storage/session_downloads \
  --output position-runs/v2-density-1 \
  --density-position-radius 0.5 --density-orientation-deg 5
```

`--density-position-radius` enables filtering and must be positive and finite.
`--density-orientation-deg` defaults to 5 and must be in `(0, 180]`. Both conditions
must match: driver world XYZ Euclidean distance at most the radius, and wrapped
heading, pitch, roll differences each at most the angle threshold. Game and map
must match exactly; local target offsets and normalized lap position do not
define redundancy. Each removed endpoint is covered by a retained pose. A SciPy
`cKDTree` queries spatial neighbors only for retained representatives, without
building an all-pairs matrix or full neighbor graph. Representatives are chosen
in a seeded shuffled traversal, then returned in original dataset order.

Filtering runs across **all sessions**. Selected endpoints are used for training;
**all excluded endpoints are used for validation**. `--val-fraction` is ignored
in density mode. At least one endpoint must be excluded; otherwise training fails
before model initialization. Targets are disjoint, but sessions may appear in
both sets. Both splits construct temporal windows from **all original frames in
their sessions**, so original steps, order, and padding are preserved. A validation
endpoint can supply history to a training window and vice versa; this is not a
held-out-session evaluation. This compares final-frame poses, not entire
motion trajectories. Filtering requires finite XYZ triples in
`driver_position`; regenerate older files missing them. Driver positions never
become model inputs. Larger thresholds remove more examples; tune the example
values to the dataset's source units. Omit the radius to retain every endpoint.
`split.json` records `density_sampling` thresholds and total candidate/selected
counts across all sessions; `train` lists selected endpoints and `val` lists all
excluded endpoints. `val_fraction` is `null` in density mode, while
`train_history` and `val_history` list the original frames in each split's sessions
for temporal runs. Source files are never removed or rewritten.

`--sequence-length 4` is the default: each example contains the current frame and
up to three preceding prepared frames from the same session and video directory.
Frames are ordered by their numeric filename suffix (`frame_2` precedes `frame_10`);
filenames within a recording must share a prefix and have unique numeric suffixes.
At the start of a recording, repeat its first frame on the left until the window
is full. Images, references, orientation, and context all follow the same window; only the
final frame's target contributes to loss and metrics. No history crosses a
training/validation split, session, recording folder, or game/map boundary.
ConvLSTM hidden and cell states (or GRU hidden state for the original model) start at zero for each window.
`--sequence-length 1` performs one step using only the current frame and
preserves single-frame inputs and schema 6 export.
Single-frame Python models remain the default when constructing `PositionModelV2`
directly; the training CLI enables four-frame memory explicitly.

Windows use consecutive **available prepared frames**, not a fixed elapsed time.
Use the same sampling cadence during training and inference. Frame-number gaps
are not used to infer elapsed time or automatically reset history; put separate
recordings in separate directories. `--batch` counts windows, so four-frame
training encodes four times as many images per batch; reduce it if GPU memory is
limited. HUD augmentation still runs independently for each real frame load;
repeated padding reuses the same augmented frame.

Training also writes `best.pt`, `last.pt`, and
`results.json`, including `train_mae` and validation MAE for every reference/axis
in car-local coordinates and source units. Each epoch prints training and validation MAE together.
Training MAE averages absolute XYZ errors over all training frames using the
predictions from the training pass, before each optimizer update. Frames receive
equal weight even when the final batch is smaller.
Each epoch also prints and saves mean 3D distance error
(`||prediction - target||`) and mean direction error (the angle between the
predicted and actual offset vectors, from 0 to 180 degrees), grouped by the
actual reference-lap offset length (`||target||`): `<0.1`, `0.1-0.25`,
`0.25-0.5`, `0.5-1`, `1-2`, `2-5`, and `>=5`. Ranges include their lower
bound and exclude their upper bound. Length and distance use source coordinate
units. `val_errors_by_offset_length` stores each range's frame count,
mean distance error, mean direction error in degrees, and valid direction count.
The console shows a separate validation section for each `(game, map_name)`,
including its frame count, MAE, and offset-length breakdown. `val_by_map` in
`results.json` and checkpoint metrics saves these sections with `game`, `map_name`,
`count`, `val_mae`, `val_mae_per_axis`, and `val_errors_by_offset_length`.
Each map also saves `val_errors_by_normalized_position`, an array of 20 sections
in lap order: `[0.00, 0.05)`, `[0.05, 0.10)`, ..., `[0.95, 1.00]`.
These use the prepared normalized lap position, include the lower bound, and
exclude the upper bound except for `1.0` in the last section. Each section contains:

- `normalized_position_start` and `normalized_position_end`: the section's lap bounds.
- `count`: the number of validation frames in this section for this game/map.
- `val_mae` and `val_mae_per_axis`: mean absolute XYZ error in car-local source units.
- `mean_distance_error`: mean 3D distance between predicted and target offsets, in source units.
- `weakness_rank`: populated sections ranked by descending mean distance error within
  this game/map; `1` identifies the weakest section. Ties follow lap order.

Section metrics weight each frame equally across batches and reset each epoch.
Sections without validation frames retain `count: 0` and `null` errors and rank;
they do not indicate perfect prediction. Higher errors identify weaker sections;
these regression metrics are not percentage accuracy. Check sample counts when
comparing sections. This breakdown is saved in `results.json`, checkpoint metrics,
and the exported best model's metadata.
The top-level metrics remain aggregated across all validation frames.
Direction averages exclude pairs where either vector is zero. Empty ranges and
undefined direction averages are printed as `n/a` and saved as `null`.
Reported angles are unweighted; near-zero offsets can have a large angle error
despite a small distance error, so interpret the two together.
The best checkpoint is selected by mean validation MAE. It then
exports that checkpoint to `best.onnx` and `best.onnx.json`, including with
`--no-upload`. The `.pt` checkpoints remain available for Python inference.

After export, `best.onnx` is uploaded to the backend using the same authentication
and binary storage as segmentation training. The name is `position_model_v2` for
the v2 entrypoint and `track-position` for the original model;
use `--no-upload` to train and export offline.
Position uploads contain one self-contained ONNX graph with
only the signed position outputs. They are stored with
`task: position` and `metadata.artifactFormat: onnx` and do not enter the Track
Vision segmentation model selection.

The backend must accept `.onnx` on `POST /ai-model/ultralytics` and preserve the
filename and metadata when serving the model. Its current `.pt` restriction and
the frontend's local Python export path require follow-up changes; use
`--no-upload` until the backend accepts ONNX. The frontend should download the
published ONNX bytes directly into ONNX Runtime and use the supplied metadata.
It no longer needs to reconstruct the PyTorch model or understand its internal
encoder/head architecture.

If export or upload fails, training exits with an error and keeps its local
checkpoints and metrics. Export and publish the saved checkpoint without
retraining with:

```bash
python -m training.image_segmentation upload-position \
  storage/image_segmentation/position-runs/run-1/best.pt --name position_model_v2
```

Passing `best.onnx` instead publishes the existing export without exporting
again. Publication reads metadata embedded in the ONNX file, so the JSON sidecar
is not required for upload. Without `--name`, publication uses `metadata.modelName`:
`position_model_v2` for the new model and `track-position` for older artifacts.

The training script can also publish an existing ONNX model through the same
uploader, skipping all training steps:

```bash
python scripts/train_position.py \
  --upload-model storage/image_segmentation/position-runs/run-1/best.onnx
```

`--manifest` and `--output` are not required in this mode. `--upload-model`
cannot be combined with `--no-upload`.

Use the same backend environment configuration described under **Upload a trained
model** below. Successful uploads print the backend model ID.

#### Track Vision ONNX contract

The graph uses ONNX opset 17 and fixed batch size 1 at the checkpoint's training
image size. All inputs and outputs are float32. `metadata.inference` describes
the names, exact shapes, preprocessing, and context order; its `schemaVersion`
is 7 for temporal models (6 for single-frame models). Reference and delta tensors
contain only the reference-lap XYZ triple for each represented frame.
References remain in world coordinates; deltas use local right/forward/up axes,
identified by `metadata.coordinateFrame` and `metadata.coordinateAxes`.
The graph has no segmentation `predictions` or `prototypes` outputs.
The interface is independent of the informational checkpoint `format` label.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| Input `images` | `[1, T, 3, imgsz, imgsz]` | RGB, NTCHW, divided by 255. Letterbox each full frame, round resized dimensions ties-to-even, center with floor offsets, and pad with RGB 114. |
| Input `references` | `[1, T, 1, 3]` | Reference-lap XYZ for each frame in source coordinates. Learned standardization is inside the graph. |
| Input `context` | `[1, T, 1 + len(game) + len(map_name)]` | Each frame's normalized lap position, then game and map-name one-hot vectors in `metadata.categories` order. |
| Input `orientation` | `[1, T, 3]` | Each frame's world heading, pitch, roll in radians; sine/cosine encoding is inside the graph. |
| Output `deltas` | `[1, 1, 3]` | Final frame's car-local reference offset: right, forward, up. |

`T` is fixed to `metadata.inference.temporal.sequenceLength`. Keep a rolling
window of aligned images, references, orientations, and contexts in **oldest-to-newest** order.
Repeat the earliest frame on the left when history is short. Clear the window
on a new session/recording, game/map change, or seek. The graph starts ConvLSTM state
from zero on every call and exposes no recurrent state input/output; all memory
comes from the supplied window. The export unrolls the ConvLSTM into ordinary tensor
operators. For schema 6, omit the `T` dimension from every input; output shape is
unchanged. `metadata.inference.orientation` declares the angle order, radians,
and world frame. Track Vision supplies the capture-time telemetry orientation
and skips position inference when any required angle is missing or nonfinite.

The frontend must validate finite reference coordinates, lap position in `[0, 1]`,
and known category values; Python's input validation is not part of the graph.
The shared model store's required `classNames` field contains the three regression
axis names from `outputNames`, rather than segmentation classes.
Category vocabularies, coordinate/output definitions, and training
metrics accompany the graph in the upload metadata. The same metadata (without
the user-selected upload `name`) is saved in `best.onnx.json` and as JSON in the
ONNX custom metadata property `acla.track-position`.

For inference, load your reference-lap XYZ points and use game/map names from the
model's saved vocabulary:

```python
import json
from pathlib import Path
from training.image_segmentation.position_data import PositionCurve
from training.image_segmentation.position_model_v2 import PositionModelV2

reference = PositionCurve.from_points(json.loads(Path("reference-lap.json").read_text()))
model = PositionModelV2.load(Path("position-runs/run-1/best.pt"))
result = model.predict_position(
    Path("frame.jpg"), 0.25, reference,
    game="acc", map_name="Monza", orientation=[1.2, -0.1, 0.3],
    history=[(Path("previous-frame.jpg"), 0.249, [1.19, -0.1, 0.3])],
)
# {"reference_delta": [dx, dy, dz]}
```

For an already loaded top-lap entry, use `PositionCurve.from_top_lap(entry)`.
V2 checkpoints include the ResNet encoder, channel projection, ConvLSTM, regression
head, RGB/reference normalization, and category vocabulary. Load them through
`PositionModelV2.load` or the shared `PositionModel.load`. Use `upload-position` to export and store their ONNX graph; the segmentation `upload`
command continues to accept segmentation checkpoints only. Uploading stores the
model for later download; the live API does not yet run position inference.
V2 checkpoints use `acla-position-resnet18-convlstm-v1` and save `sequence_length`.
Their temporal exports declare `metadata.inference.temporal.type: convlstm`;
the tensor shapes and window contract remain schema 7 (schema 6 for length 1).
Existing corrected single-frame
checkpoints without `sequence_length` load as length 1. Previous checkpoints that used
centerline inputs or YOLO encoders must be retrained from scratch using the same prepared position
dataset. Format labels remain informational; loading checks the saved context
and architecture, including the reference input width.

Accuracy needs evaluation on synchronized held-out sessions, especially when
camera view, car, track, or reference conditions change. Compare against a
position-only baseline to establish whether the images improve prediction.

Related research supports the components of this approach, rather than this
exact racing target:

- [PoseNet (ICCV 2015)](https://arxiv.org/abs/1505.07427) regresses camera pose
  from a single RGB image, demonstrating image-to-continuous-position learning.
- [FiLM (AAAI 2018)](https://arxiv.org/abs/1709.07871) conditions visual features
  on additional information. It offers a possible alternative to the simple
  feature concatenation used here; its experiments concern visual reasoning.
- [TransFuser (CVPR 2021)](https://arxiv.org/abs/2104.09224) combines image and
  LiDAR representations for driving and waypoint prediction. It is evidence
  for multimodal fusion, not a study of this exact XYZ input.

## Upload a trained model

The publication component in `publication.py` reads class names in class-ID order,
training parameters, and metrics from the saved checkpoint, exports it to ONNX,
then streams the ONNX bytes through the existing authenticated backend uploader.
Upload metadata includes `artifactFormat: onnx`. The shared backend client uses
`BACKEND_SERVER_IP`, `BACKEND_PROXY_PORT`,
`AI_SERVICE_USERNAME`, and `AI_SERVICE_PASSWORD`. Docker configures these from
the training service's environment. When running locally, make the shared
runtime package available with `export PYTHONPATH=../acla_ai_service` from
`acla_ai_training`, and configure the backend environment variables there.

To export and publish an existing trained checkpoint without retraining or
starting the local API:

```bash
python -m training.image_segmentation upload \
  storage/image_segmentation/runs/train/weights/best.pt --name track-segments
```

Use the actual run directory (`train`, `train2`, etc.). Successful uploads print
the backend model ID. An export or upload failure exits with a nonzero status and
preserves the local checkpoint; after resolving the failure, use the command above
to export and upload it without retraining. A timeout may occur after the backend
saved the record, so check its model list before repeating an uncertain upload.

### Upload through the local FastAPI endpoint

For clients that supply an ONNX export and their own metadata, the existing local
training API remains available. Start it from the training Python environment:

```bash
python -m uvicorn training.api.app:app --host 127.0.0.1 --port 8002
```

The API uses the shared backend client and its configured backend address,
`AI_SERVICE_USERNAME`, and `AI_SERVICE_PASSWORD` to authenticate. Use the same
backend environment configuration as the other training publishers.

Save `model-metadata.json` with the class names from the trained dataset's
`data.yaml`, preserving class-ID order (array index 0 is class 0):

```json
{
  "name": "track-segments",
  "task": "segment",
  "classNames": [
    "asphalt road", "curb", "runoff", "grass", "car", "other", "fence", "car pack",
    "dust", "sand", "sky", "car interior", "white line", "forest", "buildings",
    "overhead truss structure", "back mirror", "wrong way sign"
  ],
  "metadata": {
    "artifactFormat": "onnx",
    "baseModel": "yolo26n-seg.pt",
    "epochs": 100,
    "trainingRunId": "train"
  }
}
```

Upload the ONNX export and metadata to FastAPI:

```bash
curl --fail-with-body http://127.0.0.1:8002/models/ultralytics/upload \
  -F "file=@storage/image_segmentation/runs/train/weights/best.onnx" \
  -F "metadata=<model-metadata.json"
```

Use the actual run directory (`train`, `train2`, etc.) and training parameters.
The route accepts only a non-empty `.onnx` file up to 512 MiB and a JSON metadata
field up to 1 MiB; `.pt` uploads are rejected. It forwards binary models to
`POST /ai-model/ultralytics` and returns the saved backend record with HTTP 201,
including `_id`, `modelFileId`, and
`sha256`. It does not load or execute the model. Each successful upload
creates a new record, even when the name matches an existing model.

Backend storage does not activate a model or add live inference. Validation and
backend errors return non-success HTTP statuses. This raw-file endpoint does not
inspect graph contents; the training publication component and `upload`
command load local trusted checkpoints to obtain their metadata and export ONNX
automatically.

References: [Labelme](https://github.com/wkentaro/labelme),
[noVNC](https://github.com/novnc/noVNC),
[Ultralytics polygon format](https://docs.ultralytics.com/datasets/segment/),
[Ultralytics mask overlap setting](https://docs.ultralytics.com/usage/cfg/#train-settings),
[Ultralytics ONNX export](https://docs.ultralytics.com/integrations/onnx/),
[Ultralytics segmentation training](https://docs.ultralytics.com/tasks/segment/).
