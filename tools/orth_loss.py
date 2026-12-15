"""Decision target uses the original task reference, never used as a future sensor."""
import jax
import jax.numpy as j


def costs(x,ref):
    return j.sqrt(j.mean(j.square(1000.*(x-ref[:,None,:])),axis=-1)+1e-6)


def decision(pred,truth,reference):
    actual=costs(truth,reference)
    inferred=costs(pred,reference)
    # Distillation of all nine relative costs plus soft excess cost (mrad).
    gap=actual-actual.min(1,keepdims=True)
    logits=-(inferred-inferred.min(1,keepdims=True))/.5
    target=jax.nn.softmax(-gap/.5,axis=-1)
    loss=j.sum(target*(j.log(target+1e-12)-jax.nn.log_softmax(logits,axis=-1)),axis=1)
    extra=j.sum(jax.nn.softmax(logits,axis=-1)*gap,axis=1)
    return j.mean(loss+.5*extra)
