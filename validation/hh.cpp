#include <cmath>
static double phi(double u){return std::abs(u)<1e-10?1+u/2:u/(-std::expm1(-u));}
static void f(const double*y,const double*p,double I,double*z){
 const double v=y[0],m=y[1],h=y[2],n=y[3];
 z[0]=I-120*p[0]*m*m*m*h*(v-50)-36*p[1]*n*n*n*n*(v+77)-.3*(v+54.387);
 z[1]=phi(.1*(v+40))*(1-m)-4*exp(-(v+65)/18)*m;
 z[2]=.07*exp(-(v+65)/20)*(1-h)-h/(1+exp(-.1*(v+35)));
 z[3]=.1*phi(.1*(v+55))*(1-n)-.125*exp(-(v+65)/80)*n;
}
extern "C" void run(int size,int steps,int k,double*p,double*out) {
 const double dt=.02/k;
 for(int i=0;i<size;i++,p+=3){
  double y[]={-65.,0.,0.,0.},a[4],b[4],c[4],d[4],tmp[4];
  f(y,p,0,a);y[1]=y[2]=y[3]=1;f(y,p,0,b);
  for(int j=1;j<4;j++)y[j]=a[j]/(a[j]-b[j]);
  *out++=y[0];
  for(int s=0;s<steps;s++){
   const double I=s>=400&&s<2800?p[2]:0;
   for(int u=0;u<k;u++){
    f(y,p,I,a);for(int j=0;j<4;j++)tmp[j]=y[j]+dt*.5*a[j];
    f(tmp,p,I,b);for(int j=0;j<4;j++)tmp[j]=y[j]+dt*.5*b[j];
    f(tmp,p,I,c);for(int j=0;j<4;j++)tmp[j]=y[j]+dt*c[j];
    f(tmp,p,I,d);for(int j=0;j<4;j++)y[j]+=dt*(a[j]+2*b[j]+2*c[j]+d[j])/6;
   }
   *out++=y[0];
  }
 }
}
