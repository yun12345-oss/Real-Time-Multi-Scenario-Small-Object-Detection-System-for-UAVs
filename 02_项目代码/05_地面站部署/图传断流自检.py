"""凌瞰 · 图传断流自检

检查本机 RTSP 接通、三次断流重连和端口释放。
"""
from 地面站会话 import *
import socket
def test():
    link=Link()
    samples=[];outages=[];cut=None;next_cut=45
    start=now()
    try:
        link.connect()
        while now()-start<38:
            p=link.read_frame()
            if link.error:raise RuntimeError(link.error)
            if p is None:continue
            im,rx,seq,tx=p
            assert im.shape==(756,1344,3) and tx and seq
            if cut and link.recovered>len(outages):
                outages.append(round(rx-cut,3));cut=None;next_cut=len(samples)+45
            samples.append((rx-tx)*1000)
            if not cut and len(samples)>=next_cut:
                if len(outages)==3:break
                cut=now();link.interrupt()
        assert len(outages)==3
    finally:link.disconnect()
    assert link.server.poll() is not None and link.pub.poll() is not None
    assert all(not t.is_alive() for t in link.threads)
    with socket.socket() as sock:sock.bind(('127.0.0.1',18554))
    results=dict(sync_discarded=link.sync_drops,frames=link.received,interrupt_to_first_frame_s=outages,transport_ms=stats(samples),recovered=link.recovered,port_released=True)
    print(results)
    RESULTS.mkdir(exist_ok=True,parents=True)
    dump(RESULTS/'图传自检.json',results)
if __name__=='__main__':test()
