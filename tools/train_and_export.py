#!/usr/bin/env python3
"""Train an actual 4-class face-sketch neural network and package as .tflite.

This offline version uses PyTorch to train a two-hidden-layer neural network,
then writes the trained parameters into the documented TFLite FlatBuffer graph
(FULLY_CONNECTED + RELU + SOFTMAX). No hand-coded prediction rules are in app.
See tensorflow_conversion_reference.py for a standard TensorFlow converter path.
"""
from pathlib import Path
import argparse, random, math, json, struct
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ('happy','sad','surprised','neutral')
SIZE = 32

# Anti-aliased face illustration, deliberately varied in center, size, line
# width, eye location and camera rotation. All samples are synthetic.
def create_face(label, rng, variation=True):
    S = 128
    im = Image.new('L',(S,S),255)
    d = ImageDraw.Draw(im)
    cx = 64 + (rng.randint(-8,8) if variation else 0)
    cy = 64 + (rng.randint(-7,7) if variation else 0)
    r = (rng.randint(39,49) if variation else 45)
    w = rng.randint(4,7) if variation else 5
    black = rng.randint(0,35) if variation else 0
    # 85% of examples have an outline; some students omit it in a drawing.
    if not variation or rng.random() < .87:
        d.ellipse([cx-r,cy-r,cx+r,cy+r],outline=black,width=w)
    eyeY = cy-r//4 + (rng.randint(-4,4) if variation else 0)
    eyeDX = int(r*.38)
    er = rng.randint(3,6) if variation else 5
    for x in (cx-eyeDX,cx+eyeDX):
        ey = eyeY + (rng.randint(-2,2) if variation else 0)
        d.ellipse([x-er,ey-er,x+er,ey+er],fill=black)
    # Mouth occupies lower half of face; four expressions are separable.
    mouth_cy = cy + int(r*.25) + (rng.randint(-5,5) if variation else 0)
    half_w = int(r * (rng.uniform(.42,.58) if variation else .53))
    half_h = int(r * (rng.uniform(.26,.39) if variation else .32))
    if label=='happy':
        # PIL angles 0..180 produce a U-shaped smiling mouth.
        d.arc([cx-half_w,mouth_cy-half_h,cx+half_w,mouth_cy+half_h],0,180,fill=black,width=w)
    elif label=='sad':
        # 180..360 makes an upside-down mouth.
        d.arc([cx-half_w,mouth_cy-half_h,cx+half_w,mouth_cy+half_h],180,360,fill=black,width=w)
    elif label=='neutral':
        delta = rng.randint(-3,3) if variation else 0
        d.line([cx-half_w,mouth_cy+delta,cx+half_w,mouth_cy-delta],fill=black,width=w)
    else:
        ow = int(half_w*.58)
        oh = int(r*.24)
        d.ellipse([cx-ow,mouth_cy-oh,cx+ow,mouth_cy+oh],outline=black,width=w)
    if variation:
        im = im.rotate(rng.uniform(-10,10),Image.Resampling.BILINEAR,fillcolor=255)
        if rng.random()<.08:
            im=im.filter(ImageFilter.GaussianBlur(.25))
    # Standard bilinear smooth downsampling from 128x128 to 32x32.
    im = im.resize((SIZE,SIZE),Image.Resampling.BILINEAR)
    return im

def bitmap_to_input(im):
    # Black strokes are 1, white background is 0 (same convention as Java).
    return (1.0 - np.asarray(im.convert('L'),dtype=np.float32)/255.0).reshape(-1)

class EmojiMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(1024,128),nn.ReLU(),nn.Linear(128,48),nn.ReLU(),nn.Linear(48,4))
    def forward(self,x): return self.net(x)

class BufferWriter:
    """Tiny forward-writing FlatBuffer builder for a fixed TFLite v3 graph."""
    def __init__(self): self.data=bytearray(b'\0\0\0\0TFL3')
    def align(self,n): self.data.extend(b'\0'*(-len(self.data)%n))
    def write(self,fmt,value):
        pos=len(self.data); self.data.extend(struct.pack('<'+fmt,value)); return pos
    def patch(self,pos,fmt,val): struct.pack_into('<'+fmt,self.data,pos,val)
    def ref(self,pos,target):
        assert target>pos,(pos,target)
        self.patch(pos,'I',target-pos)
    def table(self,count,scalars=None):
        scalars=scalars or {}; self.align(2)
        vtable=len(self.data); self.write('H',4+2*count); self.write('H',4+4*count)
        for i in range(count): self.write('H',4+4*i)
        self.align(4); start=len(self.data); self.write('i',start-vtable)
        slots=[self.write('I',0) for _ in range(count)]
        for idx,(fmt,val) in scalars.items(): self.patch(slots[idx],fmt,val)
        return start,slots
    def vector(self,items):
        self.align(4); start=self.write('I',len(items))
        for item in items: self.write('i',item)
        return start
    def refs(self,n):
        self.align(4); start=self.write('I',n)
        return start,[self.write('I',0) for _ in range(n)]
    def bytes(self,value):
        while (len(self.data)+4)%16: self.data.append(0)
        start=self.write('I',len(value)); self.data.extend(value)
        return start
    def string(self,value):
        data=value.encode(); self.align(4); start=self.write('I',len(data))
        self.data.extend(data+b'\0'); return start

def export_tflite(model,dest):
    # The TFLite schema uses operator 9=FULLY_CONNECTED, 25=SOFTMAX,
    # builtin options 8=FullyConnectedOptions, 9=SoftmaxOptions.
    layers=[model.net[0],model.net[2],model.net[4]]
    weight_tensors=[layer.weight.detach().numpy().astype('<f4') for layer in layers]
    bias_tensors=[layer.bias.detach().numpy().astype('<f4') for layer in layers]
    tensor_descriptors=[([1,1024],0,'pixels_32x32_black_is_one')]
    data_buffers=[b'']
    for j,(w,bias) in enumerate(zip(weight_tensors,bias_tensors)):
        data_buffers.extend([w.tobytes(),bias.tobytes()])
        tensor_descriptors.extend([(list(w.shape),2*j+1,f'fc{j}_weights'),(list(bias.shape),2*j+2,f'fc{j}_bias')])
        tensor_descriptors.append(([1,w.shape[0]],0,f'fc{j}_activation' if j<2 else 'logits'))
    tensor_descriptors.append(([1,4],0,'probabilities'))
    # Index layout: 0=input, 1/2/3=FC1 weights/bias/output,
    # 4/5/6=FC2, 7/8/9=FC3, 10=softmax output.
    B=BufferWriter()
    root,rootf=B.table(5,{0:('I',3)}); B.patch(0,'I',root)
    codes,code_slots=B.refs(2); B.ref(rootf[1],codes)
    for idx,opcode in enumerate((9,25)):
        oc,ocf=B.table(4,{0:('b',opcode),2:('i',1),3:('i',opcode)})
        B.ref(code_slots[idx],oc)
    subgraphs,sub_slots=B.refs(1); B.ref(rootf[2],subgraphs)
    g,gf=B.table(5); B.ref(sub_slots[0],g)
    tensors,tslots=B.refs(len(tensor_descriptors)); B.ref(gf[0],tensors)
    for i,(shape,buf_idx,name) in enumerate(tensor_descriptors):
        tensor,tf=B.table(4,{1:('b',0),2:('I',buf_idx)})
        B.ref(tslots[i],tensor)
        B.ref(tf[0],B.vector(shape)); B.ref(tf[3],B.string(name))
    B.ref(gf[1],B.vector([0])); B.ref(gf[2],B.vector([10]))
    operators,oslots=B.refs(4); B.ref(gf[3],operators)
    specifications=[(0,[0,1,2],[3],8,1),(0,[3,4,5],[6],8,1),(0,[6,7,8],[9],8,0),(1,[9],[10],9,None)]
    for i,(op_idx,inputs,outputs,op_opts,activation) in enumerate(specifications):
        op,of=B.table(5,{0:('I',op_idx),3:('b',op_opts)})
        B.ref(oslots[i],op); B.ref(of[1],B.vector(inputs)); B.ref(of[2],B.vector(outputs))
        if op_opts==8: option,op_fields=B.table(3,{0:('b',activation)})
        else: option,op_fields=B.table(1,{0:('f',1.0)})
        B.ref(of[4],option)
    B.ref(gf[4],B.string('main'))
    B.ref(rootf[3],B.string('Emoji Sketch AI - FP32 dense neural network, four facial expressions'))
    buffers,bslots=B.refs(len(data_buffers)); B.ref(rootf[4],buffers)
    for i,raw in enumerate(data_buffers):
        buf,bf=B.table(1); B.ref(bslots[i],buf)
        if raw: B.ref(bf[0],B.bytes(raw))
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(B.data)
    assert dest.read_bytes()[4:8]==b'TFL3'
    return dest.stat().st_size

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--examples-per-class',type=int,default=2100)
    ap.add_argument('--epochs',type=int,default=16); args=ap.parse_args()
    seed=20261030; rng=random.Random(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(3)
    print('Generating synthetic training samples…',flush=True)
    x=[]; y=[]
    for idx,label in enumerate(CLASSES):
        for i in range(args.examples_per_class):
            im=create_face(label,rng,variation=True)
            x.append(bitmap_to_input(im));y.append(idx)
    x=np.asarray(x,dtype=np.float32);y=np.asarray(y,dtype=np.int64)
    inds=np.random.permutation(len(y)); x=x[inds];y=y[inds]
    split=int(len(y)*.88)
    tx=torch.from_numpy(x[:split]);ty=torch.from_numpy(y[:split]);vx=torch.from_numpy(x[split:]);vy=torch.from_numpy(y[split:])
    loader=DataLoader(TensorDataset(tx,ty),batch_size=128,shuffle=True)
    model=EmojiMLP(); optimizer=torch.optim.Adam(model.parameters(),lr=.0012,weight_decay=.00004)
    loss=nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train(); correct=0
        for xb,yb in loader:
            optimizer.zero_grad(); logits=model(xb); l=loss(logits,yb); l.backward();optimizer.step()
            correct+=(logits.argmax(1)==yb).sum().item()
        model.eval()
        with torch.no_grad():
            acc=(model(vx).argmax(1)==vy).float().mean().item()
        print(f'Epoch {epoch+1:02d} train_accuracy={correct/split:.3f} validation_accuracy={acc:.3f}',flush=True)
    model.eval()
    # Deterministic reference drawings are generated for the Android examples.
    examples=ROOT/'tools'/'reference_examples';examples.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
        for idx,label in enumerate(CLASSES):
            im=create_face(label,random.Random(100+idx),variation=False)
            im.save(examples/f'{label}.png')
            prob=torch.softmax(model(torch.from_numpy(bitmap_to_input(im)[None,:])),dim=1)[0]
            print(f'Example {label}: predicted={CLASSES[prob.argmax().item()]} confidence={prob.max().item():.3f}',flush=True)
    size=export_tflite(model,ROOT/'app/src/main/assets/emoji_sketch.tflite')
    acc=(model(vx).argmax(1)==vy).float().mean().item()
    report={'dataset':'synthetic sketches generated in tools/train_and_export.py','classes':list(CLASSES),'size':32,'train_examples':split,'validation_examples':len(y)-split,'validation_accuracy_synthetic':round(acc,4),'layers':[1024,128,48,4],'format':'TFLite FlatBuffer v3, float32, FULLY_CONNECTED/RELU/SOFTMAX','file_size_bytes':size,'seed':seed,'note':'Validation accuracy only measures randomly generated synthetic sketches. Hand-drawn performance not established.'}
    (ROOT/'tools'/'training_metrics.json').write_text(json.dumps(report,indent=2))
    print('MODEL EXPORTED',size,'bytes',flush=True)
if __name__=='__main__': main()
