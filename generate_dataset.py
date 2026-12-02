from pathlib import Path
import random, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CLASSES = ["Healthy", "Early blight", "Late blight", "Bacterial spot", "Leaf mold", "Yellow leaf curl"]

def create_leaf(label, seed, size=160):
    rng=random.Random(seed); nr=np.random.default_rng(seed)
    bg=np.zeros((size,size,3),dtype=np.uint8); bg[:]=[222,230,216]
    bg=np.clip(bg.astype(float)+nr.normal(0,4,(size,size,1)),0,255).astype("uint8")
    im=Image.fromarray(bg); d=ImageDraw.Draw(im)
    cx=cy=size//2; L=rng.randint(105,130); W=rng.randint(43,59)
    top=[]; bot=[]
    for i in range(51):
        t=i/50; x=cx-L/2+t*L; h=math.sin(math.pi*t)*W/2
        top.append((x,cy-h+rng.uniform(-1.5,1.5)))
        bot.append((x,cy+h+rng.uniform(-1.5,1.5)))
    colors={"Healthy":(54,139,59),"Early blight":(65,124,55),"Late blight":(49,100,53),
    "Bacterial spot":(60,132,56),"Leaf mold":(83,135,54),"Yellow leaf curl":(143,160,64)}
    d.polygon(top+bot[::-1],fill=colors[label])
    d.line((cx-L/2+4,cy,cx+L/2-4,cy),fill=(177,196,115),width=2)
    for t in np.linspace(.15,.85,8):
        x=cx-L/2+t*L; h=math.sin(math.pi*t)*W*.37
        d.line((x,cy,x-8,cy-h),fill=(145,177,104),width=1)
        d.line((x,cy,x-8,cy+h),fill=(145,177,104),width=1)
    def spot(n, radii, fill, outline=None):
        for _ in range(n):
            x=rng.randint(cx-48,cx+48); y=rng.randint(cy-24,cy+24); r=rng.randint(*radii)
            d.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline=outline,width=2 if outline else 1)
    if label=="Early blight": spot(rng.randint(8,16),(4,9),(104,72,39),(188,139,67))
    elif label=="Late blight": spot(rng.randint(5,10),(7,16),(39,57,39),(93,91,63))
    elif label=="Bacterial spot": spot(rng.randint(30,60),(1,3),(36,40,29))
    elif label=="Leaf mold": spot(rng.randint(15,26),(3,7),(171,176,76))
    elif label=="Yellow leaf curl":
        spot(rng.randint(12,22),(3,8),(198,194,77))
        for x in range(cx-44,cx+45,12): d.arc((x-5,cy-28,x+12,cy+28),80,270,fill=(91,110,43),width=2)
    return im.filter(ImageFilter.GaussianBlur(rng.choice([0,.2,.5])))

def generate_dataset(per_class=140, out="data/synthetic"):
    out=Path(out)
    for ci,label in enumerate(CLASSES):
        folder=out/label.replace(" ","_"); folder.mkdir(parents=True,exist_ok=True)
        for i in range(per_class):
            create_leaf(label,ci*100000+i+121).save(folder/f"{i:04d}.jpg",quality=92)
    print(f"Generated {len(CLASSES)*per_class} synthetic images.")

if __name__=="__main__": generate_dataset()
