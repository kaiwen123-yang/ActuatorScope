"""Minimal standalone simulated reversal with a new feedback callback; no plant labels needed."""
import os
import sys
from pathlib import Path
import numpy as np
import torch as t

from base37 import RUN,D,get,load,sha,write,sign
from actuator37 import Actuator,load_port
from draw37 import basic_paths


def run():
    t.set_num_threads(1)
    weight=D/'models'/'port_6101_24_48_576.pt'
    net=load_port(weight)
    data=load(basic_paths('pilot')[0])
    u=data['commands'][0]
    packets=data['rx'][0]
    # GPU calibration uses only the first 48 synthetic pairs. All later calls run on CPU.
    motor=Actuator(net,u[:48],packets[:48])
    for sent,reported in zip(u[48:],packets[48:]):
        motor.predict(sent)
        motor.consume(reported)
    plans=data['plans'][0]
    open_loop=motor.forecast(plans)
    def controller(k,packet,prior,memory):
        target=.035*np.sin(.24*k)
        deviation=target-packet[:,0]
        old_error=0. if memory is None else memory
        next_value=.8*old_error+.2*deviation
        cmd=target+.12*deviation+.03*next_value-.006*packet[:,1]
        return np.clip(cmd,prior-.045,prior+.045),next_value
    preview=motor.feedback(50,controller)
    repeat=motor.forecast(plans)
    np.testing.assert_array_equal(open_loop.response,repeat.response)
    assert open_loop.response.shape==(8,8,10,6)
    assert preview.response.shape==(1,8,50,6)
    np.testing.assert_allclose(motor.weights.sum(),1.,atol=1.e-6)
    result=dict(source=sha(__file__),weights=sha(weight),sensor_count=len(packets),
                same_open_after_feedback=True,posterior=motor.weights.tolist(),
                final_angle_mrad=(1000*open_loop.mean[:,-1,3]).tolist(),
                feedback_command=preview.commands[0,:,0].tolist(),
                forecast_shape=list(preview.response.shape))
    write(D/'results'/'example.json',result)
    print(result)


if __name__=='__main__':
    run()
