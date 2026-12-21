// Reconstruct a newly estimated observer up to a control boundary from what was issued.
// A late tick uses the previously issued absolute target, not a newly forecast offset.
namespace m31 {
extern "C" int catch32(Live32* s,int n,const unsigned char* actions,const int* src,
                       const double* received,double* states,double* weights){
    if(!s || s->j!=0 || n<0 || n>=COUNT)return -1;
    for(int j=0;j<n;j++){
        if(actions[j]>7 || src[j]<-1 || src[j]>=j*H ||
           !std::isfinite(received[2*j]) || !std::isfinite(received[2*j+1]))return -2;
    }
    Input in{s->par,s->ref};auto& m=s->model;
    for(int j=0;j<n;j++){
        const int t=j*H,idx=src[j];
        if(idx>s->past.received){
            m.obs.sensed[idx][0]=received[2*j];m.obs.sensed[idx][1]=received[2*j+1];
            observe(m,s->past,in,idx);
        }
        if(actions[j]==7){
            double ref[N]{};ref[t]=s->past.command;
            predict_step(m.obs,Input{in.par,ref},t,H,0);s->past.miss++;
        }else{
            m.last=actions[j];s->past.command=s->ref[t]+off[m.last];
            predict_step(m.obs,in,t,H,m.last);
        }
    }
    std::copy_n(m.obs.states.data(),19*K,states);
    std::copy_n(m.obs.w.data(),K,weights);
    s->j=n;
    return 0;
}
}
