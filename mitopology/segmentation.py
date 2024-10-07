import vtk
import numpy as np
from numba import cuda, jit
from mitopology.mito_object import MitoObject


def multiscale_vesselness(mito_object: MitoObject):
    if mito_object.input_type == "TIF":

        TIFFReader = vtk.vtkTIFFReader()
        errlog = TIFFReader.CanReadFile(mito_object.filename + ".tif")

        if not errlog:
            print(f"File {mito_object.filename}.tif cannot be opened.")
            return -1

        TIFFReader.SetFileName(mito_object.filename + ".tif")
        TIFFReader.Update()

        Dim = TIFFReader.GetOutput().GetDimensions()

        # if self._export_image_resampled:
        #     self.SaveImageData(TIFFReader.GetOutput())

        if Dim[2] == 1:
            avg_bkgrd = self.SampleBackgroundIntensity(TIFFReader.GetOutput().GetPointData().GetScalars())

            v = 0
            sz = 7
            Image = vtk.vtkImageData()
            Image.SetDimensions(Dim[0], Dim[1], sz)
            Image.SetSpacing(1, 1, 1)
            Image.SetOrigin(0, 0, 0)

            Scalar = vtk.vtkUnsignedShortArray()
            Scalar.SetNumberOfComponents(1)
            Scalar.SetNumberOfTuples(Dim[0] * Dim[1] * sz)
            Scalar.FillComponent(0, avg_bkgrd)

            for x in range(1, Dim[0] - 1):
                for y in range(1, Dim[1] - 1):
                    for z in range(sz):
                        if z < 2 or z > sz - 3:
                            v = avg_bkgrd + 0.1 * self.poisson_gen(avg_bkgrd)
                        else:
                            v = TIFFReader.GetOutput().GetScalarComponentAsDouble(x, y, 0, 0)
                        id = Image.FindPoint(x, y, z)
                        Scalar.SetTuple1(id, v)

            Image.GetPointData().SetScalars(Scalar)
            Image.Modified()

        else:
            if self._resample > 0:
                Resample = vtk.vtkImageResample()
                Resample.SetInterpolationModeToLinear()
                Resample.SetDimensionality(3)
                Resample.SetInputData(TIFFReader.GetOutput())
                Resample.SetAxisMagnificationFactor(0, 1.0)
                Resample.SetAxisMagnificationFactor(1, 1.0)
                Resample.SetAxisMagnificationFactor(2, self._resample / self._dxy)
                Resample.Update()

                Image = Resample.GetOutput()
                self._dz = self._dxy

            else:
                Image = TIFFReader.GetOutput()

    elif mito_object.input_type == "VTK":
        STRUCReader = vtk.vtkStructuredPointsReader()
        STRUCReader.SetFileName(mito_object.filename + "-mitovolume.vtk")
        STRUCReader.Update()

        Image = STRUCReader.GetOutput()

    else:
        print("Format not recognized.")
        return -1

    Origin = Image.GetOrigin()
    mito_object.ox = Origin[0]
    mito_object.oy = Origin[1]
    mito_object.oz = Origin[2]
    Image.SetOrigin(0, 0, 0)

    Image = self.convert16To8bit(Image)

    Dim = Image.GetDimensions()

    if not Image:
        print("Format not supported.")
        return -1

    if not mito_object.binary_input:
        N = Image.GetNumberOfPoints()

        AUX1 = vtk.vtkDoubleArray()
        AUX2 = vtk.vtkDoubleArray()
        AUX3 = vtk.vtkDoubleArray()
        VSSS = vtk.vtkDoubleArray()

        AUX1.SetNumberOfTuples(N)
        AUX2.SetNumberOfTuples(N)
        AUX3.SetNumberOfTuples(N)
        VSSS.SetNumberOfTuples(N)
        AUX1.FillComponent(0, 0.0)
        AUX2.FillComponent(0, 0.0)
        AUX3.FillComponent(0, 0.0)
        VSSS.FillComponent(0, 0.0)

        sigma = mito_object.sigmai
        while sigma <= mito_object.sigmaf + 0.5 * mito_object.dsigma:
            self.get_vesselness(sigma, Image, AUX1, AUX2, AUX3, mito_object)

            for id in range(N):
                vn = AUX1.GetTuple1(id)
                vo = VSSS.GetTuple1(id)
                if vn > vo:
                    VSSS.SetTuple1(id, vn)

            sigma += mito_object.dsigma

        VSSS.Modified()

        self.GetDivergenceFilter(Dim, VSSS)

        ImageEnhanced = vtk.vtkImageData()
        ImageEnhanced.ShallowCopy(Image)
        ImageEnhanced.GetPointData().SetScalars(VSSS)
        ImageEnhanced.SetDimensions(Dim)

        self.CleanImageBoundaries(ImageEnhanced)

        Volume = vtk.vtkDoubleArray()
        Volume.SetNumberOfComponents(1)
        Volume.SetNumberOfTuples(N)
        Volume.FillComponent(0, 0)

        ncc = self.LabelConnectedComponents(ImageEnhanced, Volume, CSz, 6, mito_object._div_threshold)

        if ncc > 1:
            for id in range(N):
                cluster = int(Volume.GetTuple1(id))
                if cluster < 0 and CSz[-cluster - 1] <= 5:
                    ImageEnhanced.GetPointData().GetScalars().SetTuple1(id, 0)

        Binary = self.BinarizeAndConvertDoubleToChar(ImageEnhanced, mito_object._div_threshold)

        if self._improve_skeleton_quality:
            self.FillHoles(Binary)

        if self._export_image_binary:
            tif_writer = vtk.vtkTIFFWriter()
            tif_writer.SetInputData(Binary)
            tif_writer.SetFileName(mito_object.filename + "_binary.tif")
            tif_writer.Write()

        self.ExportMaxProjection(Binary, mito_object.filename + ".png")

        Filter = vtk.vtkContourFilter()
        Filter.SetInputData(ImageEnhanced)
        Filter.SetValue(1, self._div_threshold)
        Filter.Update()

    else:
        Binary = vtk.vtkImageData()
        Binary.DeepCopy(Image)

        Filter = vtk.vtkContourFilter()
        Filter.SetInputData(Binary)
        Filter.SetValue(1, 0.5)
        Filter.Update()

    Surface = Filter.GetOutput()
    self.ScalePolyData(Surface, mito_object)
    self.SavePolyData(Surface, mito_object.filename + "_mitosurface.vtk")

    if mito_object._analyze:
        CCVolume = vtk.vtkTypeInt64Array()
        CCVolume.SetNumberOfComponents(1)
        CCVolume.SetNumberOfTuples(N)
        CCVolume.FillComponent(0, 0)
        ncc = self.LabelConnectedComponents(Binary, CCVolume, CSz, 26, 0)

    Skeleton = self.Thinning3D(Binary)

    Clean = vtk.vtkCleanPolyData()
    Clean.SetInputData(Skeleton)
    Clean.Update()

    Skeleton.DeepCopy(Clean.GetOutput())

    if mito_object._analyze:
        with open(mito_object.filename + ".cc", "w") as fvol:
            fvol.write("Node\tBelonging_CC\tVol_Of_Belonging_CC_From_Img_(um3)\n")
            r = [0.0, 0.0, 0.0]
            for id in range(Skeleton.GetNumberOfPoints()):
                node_id = int(Skeleton.GetPointData().GetArray("Nodes").GetTuple1(id))
                if node_id > -1:
                    Skeleton.GetPoint(id, r)
                    cc_id = int(CCVolume.GetTuple1(Binary.FindPoint(int(r[0]), int(r[1]), int(r[2]))))
                    if cc_id < 0:
                        fvol.write(f"{node_id}\t{-cc_id}\t{CSz[-cc_id - 1] * (self._dxy * self._dxy * self._dz):.5f}\n")
                    else:
                        fvol.write(f"{node_id}\t{cc_id}\t0.00000\n")

    self.ScalePolyData(Skeleton)
    self.EstimateTubuleWidth(Skeleton, Surface)
    self.EstimateTubuleLength(Skeleton)

    if mito_object.input_type == "TIF":
        TIFFReader = vtk.vtkTIFFReader()
        TIFFReader.SetFileName(mito_object.filename + ".tif")
        TIFFReader.Update()
        ImageData = TIFFReader.GetOutput()
    else:
        STRUCReader = vtk.vtkStructuredPointsReader()
        STRUCReader.SetFileName(mito_object.filename + "-mitovolume.vtk")
        STRUCReader.Update()
        ImageData = STRUCReader.GetOutput()

    ImageData.SetOrigin(0, 0, 0)
    self.MapImageIntensity(Skeleton, ImageData, 6)

    W = Skeleton.GetPointData().GetArray("Width")
    I = Skeleton.GetPointData().GetArray("Intensity")

    with open(mito_object.filename + ".txt", "w") as fw:
        fw.write("line_id\tpoint_id\tx\ty\tz\twidth_(um)\tpixel_intensity\n")
        r = [0.0, 0.0, 0.0]
        for edge in range(Skeleton.GetNumberOfCells()):
            for id in range(Skeleton.GetCell(edge).GetNumberOfPoints()):
                p = Skeleton.GetCell(edge).GetPointId(id)
                Skeleton.GetPoint(p, r)
                fw.write(
                    f"{edge}\t{id}\t{r[0]:.5f}\t{r[1]:.5f}\t{r[2]:.5f}\t{W.GetTuple1(p):.5f}\t{I.GetTuple1(p):.5f}\n")
