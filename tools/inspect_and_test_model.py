#!/usr/bin/env python3
"""Offline structural verification and NumPy emulation of the bundled .tflite graph.
Not a substitute for running LiteRT Interpreter on an Android device.
"""
import json, struct, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'app/src/main/assets/emoji_sketch.tflite'

def u16(b,p): return struct.unpack_from('<H',b,p)[0]
def u32(b,p): return struct.unpack_from('<I',b,p)[0]
def i32(b,p): return struct.unpack_from('<i',b,p)[0]

def field(b,table,num):
    vt=table-i32(b,table)
    assert 0<=vt<len(b)
    length=u16(b,vt)
    if 4+num*2>=length:return None
    offset=u16(b,vt+4+num*2)
    return table+offset if offset else None

def indirect(b,pos): return pos+u32(b,pos)
def vector(b,pos):
    start=indirect(b,pos)
    return start+4,u32(b,start)
def v_refs(b,pos):
    start,count=vector(b,pos)
    return [indirect(b,start+i*4) for i in range(count)]
def v_ints(b,pos):
    start,count=vector(b,pos)
    return [i32(b,start+i*4) for i in range(count)]

def model_tensors():
    data=MODEL.read_bytes()
    assert data[4:8]==b'TFL3','Not TFLite FlatBuffer'
    root=u32(data,0)
    assert u32(data,field(data,root,0))==3
    sg=v_refs(data,field(data,root,2))[0]
    tensors=v_refs(data,field(data,sg,0))
    operations=v_refs(data,field(data,sg,3))
    assert len(tensors)==11 and len(operations)==4
    assert v_ints(data,field(data,sg,1))==[0]
    assert v_ints(data,field(data,sg,2))==[10]
    shape=[]
    bufids=[]
    for t in tensors:
        shape.append(v_ints(data,field(data,t,0)))
        bufids.append(u32(data,field(data,t,2)))
    assert shape == [[1,1024],[128,1024],[128],[1,128],
                     [48,128],[48],[1,48],[4,48],[4],[1,4],[1,4]],shape
    buffers=v_refs(data,field(data,root,4))
    array=[]
    for index in range(1,7):
        buf=buffers[index]
        start,count=vector(data,field(data,buf,0))
        raw=np.frombuffer(data,dtype='<f4',count=count//4,offset=start)
        array.append(raw.copy())
    assert [a.size for a in array]==[128*1024,128,48*128,48,4*48,4]
    # Inspect op indexes and invocation topology.
    opcodes=v_refs(data,field(data,root,1))
    assert [struct.unpack_from('<b',data,field(data,o,0))[0] for o in opcodes]==[9,25]
    expected=[([0,1,2],[3]),([3,4,5],[6]),([6,7,8],[9]),([9],[10])]
    for op,(inp,out) in zip(operations,expected):
        assert v_ints(data,field(data,op,1))==inp
        assert v_ints(data,field(data,op,2))==out
    return array

def predict(x,arrays):
    x=np.asarray(x,dtype=np.float32).reshape(1,1024)
    for i,(m,n) in enumerate([(1024,128),(128,48),(48,4)]):
        w=arrays[i*2].reshape(n,m)
        b=arrays[i*2+1]
        x=x@w.T+b
        if i<2: x=np.maximum(x,0)
    z=x[0]-x[0].max()
    ex=np.exp(z)
    return ex/ex.sum()

if __name__=='__main__':
    arrays=model_tensors()
    out=ROOT/'tools'/'learned_weights.npz'
    np.savez_compressed(out,w1=arrays[0].reshape(128,1024),b1=arrays[1],
                        w2=arrays[2].reshape(48,128),b2=arrays[3],
                        w3=arrays[4].reshape(4,48),b3=arrays[5])
    classes=['happy','sad','surprised','neutral']
    for i,name in enumerate(classes):
        img=Image.open(ROOT/'app/src/main/assets/examples'/f'{name}.png').convert('L')
        a=1-np.asarray(img,dtype=np.float32)/255
        probs=predict(a,arrays)
        print(name,':',dict(zip(classes,map(lambda p:round(float(p),4),probs))))
        if probs.argmax()!=i: raise RuntimeError('Wrong reference sample prediction: '+name)
    print('TFLite FlatBuffer layout and trained weights PASS; model bytes:',MODEL.stat().st_size)
    print('Learned weights saved:',out)
