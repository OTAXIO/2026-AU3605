from current_run import require_current
require_current()
from align import landmarks,s,cv,np,cache
keys=s['PCA_fit']+[f['val'][0] for f in s['folds']]
points=landmarks(keys)
pred=np.stack([points[k] for k in keys])
grid=[]
for k,p in zip(keys,pred):
    im=np.load(cache/(k+'.npz'))['im']
    for a in p:cv.drawMarker(im,tuple(a.round().astype(int)),(10,255,255),cv.MARKER_CROSS,13,1)
    cv.putText(im,k,(20,35),0,.6,(255,255,255))
    grid.append(cv.resize(im,(180,180)))
while len(grid)%6:grid.append(np.zeros_like(grid[0]))
cv.imwrite('cache/fit.jpg',np.vstack([np.hstack(grid[i:i+6]) for i in range(0,len(grid),6)]))
print(np.round(pred,1))
