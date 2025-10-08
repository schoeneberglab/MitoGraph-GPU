from mitograph.gpu_pipeline import run

# process all .tif files in the folder, specify pixel sizes
# run(path='/home/zacharywang/github/MitoGraph-GPU/data/cancer_cells', xy=0.111, z=0.111)

# use adaptive thresholding
run(path='/home/zacharywang/github/MitoGraph-GPU/data/cancer_cells', xy=0.111, z=0.111, adaptive=10)

# output binary z-stack as well
# run(path='/home/zacharywang/github/MitoGraph-GPU/data/cancer_cells', xy=0.111, z=0.111, export_image_binary=True)
