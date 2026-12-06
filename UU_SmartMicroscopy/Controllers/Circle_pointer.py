import numpy as np
from skimage import measure
from ..configs import functions

class Direction_controller:
    def __init__(self):
        pass

    def step(self,image,getCentr,cell,width,IlluminationMode='_',nrings=1,reverse=0,edgeWidth=20):

        if getCentr:
            #calculate L2 based on the area of the segmented cell
            self.L2 = (0.75/np.pi)*np.sum((image==1))

            #get centroid of cell based on the coordinates of its (1st) moment
            m = measure.moments(image)

            if m[0,0] !=0:
                self.centroid = np.array([int(m[1,0]/m[0,0]), int(m[0,1]/m[0,0])])
            else:
                self.centroid = np.array([0,0])
        else:
            self.L2 = cell.internal_parameters["L2"]
            self.centroid = cell.internal_parameters["centroid"]

        #transform 0s in nan
        image = image.astype(float)
        image[image==0] = np.nan

        nextP = cell.controlled_parameters["direction"]
        ixs = np.mgrid[0:image.shape[0],0:image.shape[1]]
        distances = np.sqrt((ixs[0]-nextP[0])**2+(ixs[1]-nextP[1])**2)*image

        #get direction from centroid to the closest point of the path
        #transform nans in -inf or inf depending on reverse
        distances[np.isnan(distances)] = np.inf*(1-2*reverse)
        if reverse:
            ix = np.argmax(distances)
        else:
            ix = np.argmin(distances)
        # frontEdge = [ix//distances.shape[0],ix%distances.shape[0]]
        frontEdge = np.unravel_index(ix,distances.shape)

        #draw circle at frontEdge. Make size of edgeWidth the new size of circle. What about other shapes?
        #Modulator contract: masks are returned in [0,255], where 255 = full LED power.
        #This used to return a 0/1 mask, which only worked because the pattern was
        #max-normalized downstream; with scale-preserving output it would be nearly black.
        self.area = (ixs[0] - frontEdge[0]) ** 2 + (ixs[1] - frontEdge[1]) ** 2 < edgeWidth
        self.area = self.area.astype(np.int32) * 255

    def get_dir(self):
        return self.area