// Intersect each camera ray with the same body-space envelope at every pose.
// The capture and mechanical radiance are evaluated along that very ray.
// The wheel opening belongs to the side surface, independent of viewer azimuth.
#include <algorithm>
#include <cmath>
static double ramp(double t){
    t=std::clamp(t,0.,1.);
    return t*t*(3-2*t);
}
extern "C" void visibility(const double* c,const double* geom,int w,int h,int arches,
                           const float* scan,const float* layered,float* weights) {
    for(int v=0;v<h;v++) for(int u=0;u<w;u++){
        int j=v*w+u;
        if(scan[4*j+3]<.12f || layered[4*j+3]<.10f) continue;
        double a=(u-c[13])/c[12],b=(v-c[14])/c[12],r[3];
        for(int i=0;i<3;i++) r[i]=c[9+i]+a*c[3+i]+b*c[6+i];
        double t=0.,exit=1e4;
        // Infinite lower extent for the side walls. Their signed hit height
        // relative to the undertray gives a soft transition at the hem.
        for(int i=0;i<2;i++){
            double s=std::abs(r[i])<1e-10?1e-10:r[i];
            double m=(-geom[i]-c[i])/s,n=(geom[i]-c[i])/s;
            t=std::max(t,std::min(m,n));
            exit=std::min(exit,std::max(m,n));
        }
        if(r[2]<-1.e-10) t=std::max(t,(.802-c[2])/r[2]);
        if(t>=exit) continue;
        double x=c[0]+t*r[0],y=c[1]+t*r[1],z=c[2]+t*r[2];
        double q=ramp((z+.528)/.089)*ramp((.916-z)/.075);
        if(arches && q>0){
            // Cylinder through the near wheel. The face plane is slightly
            // narrower than the painted flank.
            for(int s:{-1,1}){
                if(r[1]*s>=-1.e-7)continue;
                double tw=(s*(geom[4]+.104)-c[1])/r[1];
                if(tw<0 || tw-t>.45)continue;
                double dx=std::min(std::abs(c[0]+tw*r[0]-geom[2]),std::abs(c[0]+tw*r[0]-geom[3]));
                double radius=std::hypot(dx,c[2]+tw*r[2]-geom[5]);
                q*=ramp((radius-geom[6]+.010)/.048);
            }
        }
        q*=ramp((scan[4*j+3]-.12)/.62)*ramp((layered[4*j+3]-.10)/.63);
        weights[j]=float(q);
    }
}
