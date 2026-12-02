import numpy as np
from PIL import Image

def extract_features(image):
    if not isinstance(image,Image.Image): image=Image.open(image)
    a=np.asarray(image.convert("RGB").resize((96,96))).astype(np.float32)/255.0
    r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
    mx=a.max(axis=2); mn=a.min(axis=2); sat=(mx-mn)/(mx+1e-6)
    excess=g-(r+b)/2
    gray=.299*r+.587*g+.114*b
    vals=[]
    for channel in (r,g,b,sat,excess):
        h,_=np.histogram(channel,bins=20,range=(-1,1) if channel is excess else (0,1),density=True)
        vals.extend(h.tolist())
    dx=np.diff(gray,axis=1); dy=np.diff(gray,axis=0)
    vals.extend([a.mean(),a.std(),r.mean(),g.mean(),b.mean(),sat.mean(),sat.std(),
                 excess.mean(),np.abs(dx).mean(),np.abs(dy).mean(),
                 *np.quantile(gray,[.05,.25,.5,.75,.95])])
    return np.asarray(vals,dtype=np.float32)
