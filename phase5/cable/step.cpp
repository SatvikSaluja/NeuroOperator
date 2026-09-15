// Fixed-geometry single-rank cable baseline for the archived HNN Jones mesh.
// Equations and table grids follow the vendored HNN mechanisms (see METHODS).
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <cstddef>

namespace {
constexpr double temp=37.0;
const double adj=std::pow(2.3,(temp-23.-30.7)/10.);
struct Rate {double inf,tau;};
inline Rate gate(double a,double b,double factor=1.) {
 return {a/(a+b),1./(factor*(a+b))};
}
inline double trap(double x,double d) {
 return std::abs(x/d)<1.e-6 ? d*(1.-x/(2*d)) : x/(std::exp(x/d)-1.);
}
template<int N,int K,int A,int B> struct Table {
 using Row=std::array<Rate,K>;
 std::array<Row,N+1> data;
 template<class F> Table(F f){
  for(int i=0;i<=N;i++) data[i]=f(A+i*((B-A)/double(N)));
 }
 inline Row operator()(double v)const{
  double x=std::clamp((v-A)*(double(N)/(B-A)),0.,double(N));
  int i=std::min(int(x),N-1);
  double r=x-i;
  Row out;
  for(int j=0;j<K;j++){
   auto a=data[i][j],b=data[i+1][j];
   out[j]={a.inf+r*(b.inf-a.inf),a.tau+r*(b.tau-a.tau)};
  }
  return out;
 }
};
const Table<200,3,-100,100> hh([](double v){
 return std::array<Rate,3>{
  gate(.1*trap(-v-40.,10.),4.*std::exp(-(v+65.)/18.)),
  gate(.07*std::exp(-(v+65.)/20.),1./(std::exp(-(v+35.)/10.)+1.)),
  gate(.01*trap(-v-55.,10.),.125*std::exp(-(v+65.)/80.))};
});
const Table<199,3,-120,100> slow([](double v){
 return std::array<Rate,3>{
  gate(.001*trap(-v-30.,9.),.001*trap(v+30.,9.),adj),
  gate(.055*trap(-27.-v,3.8),.94*std::exp((-75.-v)/17.),adj),
  gate(.000457*std::exp((-13.-v)/50.),.0065/(std::exp((-v-15.)/28.)+1.),adj)};
});
const Table<641,3,-120,40> dend([](double v){
 return std::array<Rate,3>{
  Rate{1./(1.+std::exp((v+75.)/5.5)),1./(std::exp(-14.6-.086*v)+std::exp(-1.87+.07*v))},
  Rate{1./(1.+std::exp((-v-56.)/6.2)),.204+.333/(std::exp((v+15.8)/18.2)+std::exp((-v-131.)/16.7))},
  Rate{1./(1.+std::exp((v+80.)/4.)),v< -81.?.333*std::exp((v+466.)/66.6):9.32+.333*std::exp((-v-21.)/10.5)}};
});
inline void evolve(double &a, Rate f,double dt){
 a+=(1.-std::exp(-dt/f.tau))*(f.inf-a);
}
struct Contact {int target,r; double weight,delay;};
struct Impulse {int target,r;double weight;};
struct Syn {double rise=0,decay=0;};
struct Node {
 int gid,parent;
 double axial,z,v0,area,cm,na,k,leak,el,m,h,n,km,nm,ca,mc,hc,ar,ma,cat,mt,ht,kca,nc,taur,cai,eca;
};
}
// t=0 and all steps to 80 ms exclusive. Inputs contain only anatomy, gains,
// external timestamps and fixed numerical settings. One row per spatial node.
extern "C" int simulate(int N,int n,int E,const int *counts,const int *soma,
 const int *order,const double *nodes,const double *edges,const double *events,
 const double *gain,double *output,double *voltage,int *spikes,int *ng,
 int second,int delivery,int calcium) {
 if(n<10 || n>80 || N<24 || N>1600)return -1;
 const double dt=1./n;
 const int T=n*80;
 const int real=counts[0],basket=counts[1],upper=counts[2];
 std::vector<Node> a(N);
 std::vector<double> v(N),rhs(N),diag(N),base(N),ica(N);
 std::vector<int> sites;
 std::vector<std::array<Syn,4>> syn(N);
 std::vector<bool> active(N);
 std::vector<std::vector<Impulse>> queue(T+1);
 std::array<std::vector<Contact>,69> outgoing;
 double up[4],down[4],norm[4];
 for(int r=0;r<4;r++){
  double t1=(r%2)?1.:.5,t2=(r%2)?20.:5.;
  double peak=std::log(t2/t1)/(1./t1-1./t2);
  norm[r]=1./(std::exp(-peak/t2)-std::exp(-peak/t1));
  up[r]=std::exp(-dt/t1);down[r]=std::exp(-dt/t2);
 }
 for(int j=0;j<N;j++){
  const double *x=nodes+29*j;
  a[j]={int(x[0]),int(x[1]),x[2],x[3],x[4],x[5],x[6],x[7],x[8],x[9],x[10],x[11],x[12],x[13],x[14],x[15],x[16],x[17],x[18],x[19],x[20],x[21],x[22],x[23],x[24],x[25],x[26],x[27],x[28]};
  v[j]=x[4];base[j]+=x[2]+x[5]*1.e-5*x[6]*n;
  if(a[j].parent>=0)base[a[j].parent]+=x[2];
 }
 for(int j=0;j<E;j++){
  const double *x=edges+6*j;
  int source=x[0],target=x[1],r=x[2],key=x[5];
  if(source<0 || source>=69 || target<0 || target>=real || r<0 || r>=4)return -2;
  outgoing[source].push_back({target,r,x[3]*(key?gain[key-1]:1.)*gain[r+2]*norm[r],x[4]});
  if(!active[target]){active[target]=true;sites.push_back(target);}
 }
 auto emit=[&](int gid,double t){
  if(t<0)return;
  for(auto &c:outgoing[gid]){
   int ix=int(std::floor((t+c.delay)*n+.5+delivery*1.e-8));
   if(ix>=0 && ix<T)queue[ix].push_back({c.target,c.r,c.weight});
  }
 };
 for(int j=0;j<45;j++)emit(24+j,events[j]);
 for(int j=0;j<24;j++)emit(24+j,events[45+j]);
 const double ca_scale=132.32668565108486/std::log(2./.0001);
 const double ca_drive=1.e4/(2.*96485.3*.1);
 for(int k=0;k<T;k++){
  // Dipole projection from signed axial currents. Emit spikes only on upcrossing.
  for(int g=0;g<24;g++)voltage[g*T+k]=v[soma[g]];
  for(int j=0;j<N;j++){
   auto &c=a[j];
   if(k>0 && c.parent>=0 && c.z!=0.)output[c.gid*T+k]+=(v[c.parent]-v[j])*c.axial*c.z;
  }
  for(auto &ev:queue[k]){
   auto &q=syn[ev.target][ev.r];
   q.rise+=ev.weight;q.decay+=ev.weight;
  }
  std::copy(base.begin(),base.end(),diag.begin());
  std::fill(rhs.begin(),rhs.end(),0.);
  for(int j=0;j<real;j++){
   auto &c=a[j];
   double gna=c.na*c.m*c.m*c.m*c.h;
   double gk=c.k*c.n*c.n*c.n*c.n;
   if(j>=basket)gk+=1.e-4*adj*c.km*c.nm;
   double G=gna+gk+c.leak;
   double drive=gna*50.-gk*77.+c.leak*c.el;
   if(j>=upper){
    double gc=1.e-4*adj*c.ca*c.mc*c.mc*c.hc;
    double gt=c.cat*c.mt*c.mt*c.ht;
    double ga=c.ar*c.ma;
    double gkc=1.e-4*adj*c.kca*c.nc;
    G+=gc+gt+ga+gkc;
    drive+=gc*c.eca+gt*125.-ga*35.-gkc*77.;
    ica[j]=gc*(v[j]-c.eca);
   }
   double area=c.area*.01;
   diag[j]+=G*area;
   rhs[j]=area*(drive-G*v[j]);
  }
  for(int j:sites){
   for(int r=0;r<4;r++){
    auto &s=syn[j][r];double g=s.decay-s.rise;
    diag[j]+=g;rhs[j]+=g*((r<2?0.:-80.)-v[j]);
    s.decay*=down[r];s.rise*=up[r];
   }
  }
  for(int j=0;j<N;j++){
   int p=a[j].parent;
   if(p>=0){double i=a[j].axial*(v[p]-v[j]);rhs[j]+=i;rhs[p]-=i;}
  }
  // Tree elimination and back substitution for the implicit voltage increment.
  for(int r=N-1;r>=0;r--){
   int j=order[r],p=a[j].parent;
   if(p>=0){double f=a[j].axial/diag[j];diag[p]-=f*a[j].axial;rhs[p]+=f*rhs[j];}
  }
  for(int r=0;r<N;r++){
   int j=order[r],p=a[j].parent;
   if(p>=0)rhs[j]+=a[j].axial*rhs[p];
   rhs[j]/=diag[j];v[j]+=rhs[j];
  }
  for(int g=0;g<24;g++){
   if(k+1<T && voltage[g*T+k]<=0. && v[soma[g]]>0.){
    if(ng[g]>=64)return -3;
    spikes[g*64+ng[g]++]=k+1;
    emit(g,(k+1)*dt+1.e-10);
   }
  }
  for(int j=0;j<real;j++){
   Node &c=a[j];double w=v[j];
   auto f=hh(w);
   evolve(c.m,f[0],dt);evolve(c.h,f[1],dt);evolve(c.n,f[2],dt);
   if(j<basket)continue;
   auto z=slow(w);evolve(c.nm,z[0],dt);
   if(j<upper)continue;
   evolve(c.mc,z[1],dt);evolve(c.hc,z[2],dt);
   auto u=dend(w);evolve(c.ma,u[0],dt);evolve(c.mt,u[1],dt);evolve(c.ht,u[2],dt);
   double old_ca=c.cai;
   c.cai+=(1.-std::exp(-dt/c.taur))*(.0001+c.taur*std::max(0.,-ica[j]*ca_drive)-c.cai);
   evolve(c.nc,gate(.01*((calcium&1)?old_ca:c.cai),.02,adj),dt);
   c.eca=ca_scale*std::log(2./((calcium&2)?old_ca:c.cai));
  }
 }
 return 0;
}
