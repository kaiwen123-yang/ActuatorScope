// Offline prefixes. The acquisition ABI deliberately has no tail measurements.
#include "deploy/p17_drive.cpp"
#include <memory>
extern "C" void prefix24(int n, const double* bank, const double* rx200,
                         const double* command40, double* out) {
    const double plan[7*200]{}, gain[7]{}, ref[200]{};
    for (int i=0;i<n;i++) {
        auto q=std::make_unique<p13::Planner>(bank,plan,gain,ref,
                  rx200+i*200*8,command40+i*40,200,4,0,1,0);
        // Variant 6 runs the two improvement steps and the discrete drive search
        // on 200 samples only. It must never be changed to read last40 here.
        drive17::identify(*q,nullptr,6);
        q->advance(0,0);
        for (int m=0;m<4;m++) for (int t=0;t<240;t++) for (int c=0;c<2;c++)
            out[((i*4+m)*240+t)*2+c]=q->history[0][m][t][c];
    }
}
