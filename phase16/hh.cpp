#include <cmath>
static double rate(double x){return x==0?1:-x/std::expm1(-x);}
extern "C" void run(double *p,double *x,double *y,int N){
 for(int i=0;i<N;i++){
 double v=-65,m=0,h=0,n=0;
 for(int j=0;j<128;j++){
 for(int k=0;k<20;k++){
 auto adv=[&](double s,double a,double b){double q=a/(a+b);return (j+k)?q+(s-q)*exp(-.025*(a+b)):q;};
 m=adv(m,rate((v+40)/10),4*exp(-(v+65)/18));
 h=adv(h,.07*exp(-(v+65)/20),1/(1+exp(-(v+35)/10)));
 n=adv(n,.1*rate((v+55)/10),.125*exp(-(v+65)/80));
 double A=120*(.7+.6*p[0])*pow(m,3)*h,B=36*(.7+.6*p[1])*pow(n,4),L=.3*(.7+.6*p[2]),s=A+B+L;
 double q=(16*x[i*128+j]+50*A-77*B-54.387*L)/s;
 v=q+(v-q)*exp(-.025*s);
 }
 y[i*128+j]=v;
 }
 }
}
