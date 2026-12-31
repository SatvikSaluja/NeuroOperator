#include <algorithm>
#include <cmath>
// Classical squid-axon rates at 6.3 C, time in ms, current density in uA/cm2.
double trap(double x) {return std::abs(x)<1e-8 ? 10.0 : -x/std::expm1(-x*.1);}
extern "C" void hh(double i, double na, double k, double *p) {
    double v=-65, m=.0529325,h=.5961208,n=.3176769;
    const double dt=.025;
    auto gate=[](double x,double a,double b) {
        double z=a/(a+b);
        return z+(x-z)*std::exp(-.025*(a+b));
    };
    for(int t=0;t<128;++t){
        for(int j=0;j<20;++j){
            m=gate(m,.1*trap(v+40),4*std::exp(-(v+65)/18));
            h=gate(h,.07*std::exp(-(v+65)/20),1/(1+std::exp(-(v+35)*.1)));
            n=gate(n,.01*trap(v+55),.125*std::exp(-(v+65)/80));
            double g1=na*120*m*m*m*h,g2=k*36*n*n*n*n;
            double g=g1+g2+.3;
            double target=((t>=16?i:0)+g1*50-g2*77-.3*54.387)/g;
            v=target+(v-target)*std::exp(-dt*g);
        }
        p[t]=v;
    }
}
