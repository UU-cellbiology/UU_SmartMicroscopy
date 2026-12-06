import numpy as np
from skimage import measure
from ..configs import functions

class Direction_controller:
    def __init__(self):
        pass

    def step(self,image,getCentr,cell,width,IlluminationMode='_',nrings=1,reverse=0,edgeWidth=20):

        #get centroid of cell based on the coordinates of its (1st) moment
        m = measure.moments(image)

        #for this specific cell from input
        if getCentr:
            #calculate L2 based on the area of the segmented cell
            self.L2 = (0.75/np.pi)*np.sum((image==1))

            if m[0,0] !=0:
                self.centroid = np.array([int(m[1,0]/m[0,0]), int(m[0,1]/m[0,0])])
            else:
                self.centroid = np.array([0,0])
        else:
            self.L2 = cell.internal_parameters["L2"]
            self.centroid = cell.internal_parameters["centroid"]

        #get direction from centroid to the closest point of the path
        nextP = cell.controlled_parameters["direction"]
        projection = (nextP - self.centroid)*(-1)**reverse

        # get gradient pattern
        if 'gradient' in IlluminationMode:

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

            frontEdge = np.unravel_index(ix,distances.shape)

            r = np.sqrt(np.sum((frontEdge - self.centroid)**2))

            #Modulator contract: masks span [0,255], where 255 = full LED power.
            #The gradient ramps up to full scale; nrings must NOT scale it, otherwise a single
            #wavegradient cell dims every other cell in the experiment (ringnumber is global).
            gradPatt = functions.illuminationgradient(image.shape[1], image.shape[0], [self.centroid[1],self.centroid[0]], 0, 1.1*r, 255)
            #return modulator image as an overlap between the edge of the cell, a sector of a circle from the centroid to the defined direction, and the area of the segmented cell
            self.area = gradPatt*functions.sector_mask(image.shape,self.centroid, projection, width)
            # import matplotlib.pyplot as plt
            # plt.imshow(self.area)
            # plt.show()

            if IlluminationMode == 'wavegradient':
                RADIUSLIST = np.linspace(0, r, nrings+1)
                RINGPATT = [ functions.ring(image.shape[1], image.shape[0], [self.centroid[1], self.centroid[0]], RADIUSLIST[i], RADIUSLIST[i+1]) for i in range(nrings) ]
                cone = functions.sector_mask(image.shape, self.centroid, projection, width)
                for i in range(len(RINGPATT)):
                    #rings are projected one at a time, so each one carries full scale
                    RINGPATT[i] = RINGPATT[i] * cone * 255

                self.listOfMasks = RINGPATT

            else:
                self.listOfMasks = []

        else:
            #return modulator image as an overlap between the edge of the cell, a sector of a circle from the centroid to the defined direction, and the area of the segmented cell
            self.area =  functions.cell_edge(image,edgeWidth)*functions.sector_mask(image.shape,self.centroid, projection, width)*(np.int32(image)==1)*255

    def get_dir(self):
        return self.area