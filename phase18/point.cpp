#include <cmath>
#include <algorithm>
// Millivolts relative to rest, ms, fitted R in megaohm, current in nA.
extern "C" void point(int family, int n, double a, double rest, double tau, double R,
                     double threshold,double scale,int option,double* y) {
 double v=0, w=0, d=0, z=-65, u=.2*z;
 int refractory=0;
 for(int j=0;j<n;j++){
  double I=(j>=16 && j<2016)?a*R*scale:0;
  bool fired=false;
  if (family==2){
    for(int s=0;s<5;s++){
      const double old=z;
      z+=.1*(.04*z*z+5*z+140-u+I*5/threshold);
      u+=.1*.02*(.2*old-u);
      if (z>=30){z=-65;u+=option?8:4;fired=true;}
    }
    y[j]=fired?30:rest+z+65;continue;
  }
  for(int s=0;s<5;s++){
    double exp_term=family==1?2*std::exp(std::min(10.,(v-threshold)/2)):0;
    double coupling=family==3?.7*(d-v):0;
    if(family==3)d+=.1*(.7*(v-d)-d)/(2*tau);
    w-=.1*w/100;
    if(refractory){refractory--;continue;}
    v+=.1*(I-v+exp_term+coupling-w)/tau;
    if(v>=(family==1?threshold+10:threshold)){
      fired=true;
      v=option?-6:-2;
      if(family!=0)w+=option?5:1;
      refractory=20;
    }
  }
  y[j]=fired?30:rest+v;
 }
}
