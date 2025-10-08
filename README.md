<p align="center">
  <img src="doc/mitograph.png" width="auto" height="380" title="MoCo Logo">
</p>

MitoGraph is a fully automated image processing method and software dedicated to calculating the three-dimensional morphology of mitochondria in live cells. MitoGraph is currently optimized and validated only for quantifying the volume and topology of tubular mitochondrial networks in budding yeast [1,2]. However, MitoGraph can also be applied to mitochondria in other cell types and possibly other intracellular (or tissue) structures, with proper validation. MitoGraph is continuously being updated. Please contact us if you have questions that go beyond those discussed in [1,2] or any request that would make MitoGraph a better tool for your research.

**MitoGraph now runs on GPU in Python ✓**


Matheus Viana - vianamp@gmail.com

Siddharth Nahar - siddharth.primary.dev@gmail.com

Zichen Wang - ziw056@ucsd.edu


### How to Install

Please follow the steps below to install MitoGraph:

1. Clone the Git repository and open the terminal in the folder

2. Create a virtual environment and install dependencies:

```bash
conda env create -n mitograph-gpu -f env.yml
```

Using Python venv:
```bash
conda activate mitograph-gpu
```

### How to Run MitoGraph

We have provided some test .tif files under `.data/`

In python, first import the package:
```python
from mitograph.gpu_pipeline import run
```
Then, run segmentation by specifying the path and pixel sizes:
```python
run(path='/home/zacharywang/github/MitoGraph-GPU/data/cancer_cells', xy=0.111, z=0.111)
```

You can find the same code in `run_mitograph_gpu.py` file and adapt to your dataset.

Run mitograph in command line with:
```bash
python run_mitograph_gpu.py
```

#### Optional Flags

`scales=[a,b,c]` where a, b and c are numeric values specifying the initial, final and total number of scales which should be used by MitoGraph [1].

`threshold=a` where a is numeric value in the range [0,1] for the post-divergence threshold.

`adaptive=a` where a is a numeric integer value specifying that the input image should be split into a x a blocks before the segmentation. This is useful for images with high variation of pixel intensity.

`export_image_binary=True` exports the segmented binary z-stack in the same dimensions as the input fluorescence image in addtion to MIP image.

`binary=True` indicates that the input is a binary image.

`vtk=True` indicates that the input data is of VTK Imagedata type.

---

### MitoGraph Outputs

The output of MitoGraph will be saved in the same directory as the input images.

**Config files**

* __mitograph.config__ - Stores the parameters used to run MitoGraph and the date and time when the analysis was complete.

**Data files**

* __filename.gnet__ - Connection list of type `node_i` `node_j` of the graph that represents the mitochondria. First line of this file gives the total number of nodes.
* __filename.coo__ - Coordinates xyz of nodes in the graph.
* __filename.mitograph__ - Mitochondrial attributes: volume from voxels, average width (µm), std width (µm),  total length (µm) and volume from length (µm3).
* __filename.txt__ - Coordinates of all the points along the mitochondrial skeleton as well as the local width (µm) and original pixel intensity.

**Image files**

* __filename.png__ - Max projection of mitochondria after MitoGraph thresholding. Can be used for fast assessment of MitoGraph segmentation result.
* __filename_binary.tif__ - Full z-stack of mitochondria after MitoGraph thresholding.

**Visualization files that can be open using [Paraview](https://www.paraview.org/)**

* __filename_skeleton.vtk__ - Mitochondrial skeleton. This file contains information about mitochondrial tubule width, pixel intensity, edge length and nodes position that can be viewd in Paraview by setting the coloring mode.
* __filename_mitosurface.vtk__ - Mitochondrial surface.

---

### References

[1] - Matheus P Viana, Swee Lim, Susanne M Rafelski, Quantifying Mitochondrial Content in Living Cells (2015), Biophysical Methods in Cell Biology, (125) - 77-93 (http://www.sciencedirect.com/science/article/pii/S0091679X14000041)

[2] - Viana, M.P., Brown, A.I., Mueller, I.A., Goul, C., Koslover, E.F. and Rafelski, S.M., 2020. Mitochondrial Fission and Fusion Dynamics Generate Efficient, Robust, and Evenly Distributed Network Topologies in Budding Yeast Cells. Cell Systems (https://www.cell.com/cell-systems/fulltext/S2405-4712(20)30035-1)
