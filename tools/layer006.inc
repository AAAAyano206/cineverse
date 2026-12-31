// Series spring in the same inward body axis as the 005 roof columns.
// layerK and layerLimit are supplied by the digest-checked source builder.
struct Site006 {
 double q,p;
 bool active,infeasible;
};

static Site006 series006(double gap,double projection,double rhs,double diag,
                         double col,double y0,double hard,double old_p,double cap){
 const double free_q=rhs/diag;
 if(projection<=1.e-4 || gap<=projection*free_q)
  return {free_q,old_p,false,false};
 const double required=gap/projection;
 auto plastic=[&](double q){return clamp((col*q-y0)/hard,old_p,cap);};
 auto displacement=[&](double q){
  return q+(plastic(q)-old_p)+clamp((diag*q-rhs)/layerK,0.,layerLimit);
 };
 // No tensile reaction is available below free_q. If the plastic branch
 // already overshoots at zero force, report the incompatible constraint.
 if(displacement(free_q)>required){
  return {free_q,old_p,false,displacement(free_q)-required>1.e-12};
 }
 double lo=free_q,hi=required;
 for(int j=0;j<56;++j){
  double mid=lo+.5*(hi-lo);
  if(mid==lo || mid==hi)break;
  if(displacement(mid)<required)lo=mid;
  else hi=mid;
 }
 return {hi,plastic(hi),true,false};
}

static thread_local double *layer006=nullptr,*guard006=nullptr;
extern "C" void observe006(double *layer,double *guard){
 layer006=layer;
 guard006=guard;
}

// A passive observer, called once per accepted microstep, never in a trial.
// Car index 0 is blue, index 1 is silver. Time fields are absolute seconds.
struct Observer006 {
 double old_e[2][16]={},site_peak[2][16]={},force_peak=0.;
 template<class Vehicle>
 void record(const Vehicle& c,const V* nodes,int frame,int n,bool first,double t,double dt){
  const auto& roof=c.roof_contact;
  const double projection=max(0.,-c.a.z.z);
  double *g=guard006+frame*13;
  double bottom=100.,energy=0.,total_force=0.;
  if(first && n==0)force_peak=0.;
  for(int i=0;i<16;i++){
   double *r=layer006+((frame*2+n)*16+i)*12;
   const double e=roof.skin[i],de=e-old_e[n][i],normal=roof.frame[i][6];
   const double axial=projection*normal,work=axial*de;
   if(!isfinite(e) || !isfinite(normal) || !isfinite(work))throw 7;
   old_e[n][i]=e;
   if(first)site_peak[n][i]=0.;
   r[0]=e;
   r[1]=first?e:min(r[1],e);
   r[2]=max(r[2],e);
   r[3]=.5*layerK*e*e;
   // Right-end quadrature. A jump to zero force contributes zero work,
   // even if the stored energy decreases during that step.
   r[4]+=work;
   r[5]+=max(0.,work);
   r[6]+=min(0.,work);
   r[7]+=(e==layerLimit);
   if(normal>0.){
    if(!r[8])r[8]=t;
    r[9]=t;
    if(normal>site_peak[n][i]){site_peak[n][i]=normal;r[10]=t;}
   }
   r[11]+=abs(de);
   if(n!=0)continue;
   const double base=c.roof[i]+roof.elastic[i];
   if(projection>0.){
    const double height=c.p.z+c.a(nodes[i]-Z*(base+layerLimit)).z;
    if(!isfinite(height))throw 8;
    bottom=min(bottom,height);
   }
   energy+=r[3];
   total_force+=normal;
   g[9]=max(g[9],abs(e-clamp(axial/layerK,0.,layerLimit)));
   if(normal>0.)g[10]=max(g[10],abs(c.p.z+c.a(nodes[i]-Z*(base+e)).z));
  }
  if(n!=0)return;
  if(projection>0.){
   if(!g[0] || bottom<g[1]){g[1]=bottom;g[2]=t;}
   g[0]+=1;
   g[3]+=(bottom < -1.e-6);
   g[4]+=dt*(bottom < -1.e-6);
  }
  if(energy>g[5]){g[5]=energy;g[6]=t;}
  g[7]=max(g[7],double(roof.sweeps));
  g[8]=max(g[8],roof.last_update);
  if(total_force>force_peak){force_peak=total_force;g[11]=t;}
  g[12]+=roof.infeasible;
 }
};
