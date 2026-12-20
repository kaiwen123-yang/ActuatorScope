// Read-only alternative weighting. This does not overwrite the observer's recurrent state.
#include "p17_drive.cpp"
extern "C" int lag_choice(void* ptr,const double* prob) {
    const auto& q=*static_cast<p13::Planner*>(ptr);
    double w[4];
    for(int m=0;m<4;m++) {
        int lag=static_cast<int>(q.theta[0][m][7])-1;
        if(lag<0 || lag>3) return -1;
        w[m]=q.weight[m]*(.5+2.*prob[lag]);
    }
    double best=1.e100;
    int pick=-1;
    for(int j=0;j<49;j++){
        double score=0.;
        for(int m=0;m<4;m++) score+=w[m]*q.raw[m][j];
        if(score<best){best=score; pick=j;}
    }
    return pick;
}
