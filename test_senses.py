# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)

from senses import *
def test_gate(): assert gate(True,True,0.01) and not gate(True,False,0.99) and not gate(False,True,0.99)
def test_sign(): assert pattern_match([0,1],[0,1])>0.99 and pattern_match([3.14159,4.14159],[0,1])<-0.99
def test_crystal(): assert simulate(1)["R"]>0.9
def test_blind_erases(): assert simulate(1,Kn=3.0,aware=False)["identity"]<simulate(1,Kn=2.0,aware=True)["identity"]
def test_transfer(): assert transfer(0)>0.99 and transfer(0.5)<-0.99
if __name__=="__main__":
    for f in [test_gate,test_sign,test_crystal,test_blind_erases,test_transfer]: f();print(f.__name__,"ok")
