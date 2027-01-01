// Single-thread supersampled fragment pass. xy in ROI pixels, z in camera metres.
// Albedo from the originating car plate. World normals for broad sky/deck lobes.
#include <algorithm>
#include <cmath>
#include <cstdint>
struct V342 { float x,y,z,px,py,pz,u,v; };
extern "C" void pieces342(const V342* p,const int* faces,int count,int k,
                         const unsigned char* src,int stride,int rows,int cols,
                         unsigned char* out,float* depth) {
  for(int i=0;i<count;++i) {
    auto f=faces+i*4;const int m=f[3];
    auto a=p[f[0]],b=p[f[1]],c=p[f[2]];
    float xb=b.x-a.x,yb=b.y-a.y,xc=c.x-a.x,yc=c.y-a.y;
    float det=xb*yc-xc*yb;
    if(std::abs(det)<1e-6f)continue;
    float ex=b.px-a.px,ey=b.py-a.py,ez=b.pz-a.pz;
    float gx=c.px-a.px,gy=c.py-a.py,gz=c.pz-a.pz;
    float nx=ey*gz-ez*gy,ny=ez*gx-ex*gz,nz=ex*gy-ey*gx;
    float scale=1.f/std::sqrt(std::max(1e-25f,nx*nx+ny*ny+nz*nz));
    nx*=scale;ny*=scale;nz*=scale;
    float dot=(nx*a.px+ny*a.py+nz*a.pz)/std::sqrt(a.px*a.px+a.py*a.py+a.pz*a.pz);
    if(dot>0.f){ny=-ny;dot=-dot;}
    float reflected=a.py/a.pz-2.f*ny*dot;
    float sky=std::clamp((.23f-reflected)*1.7f,0.f,1.f);
    float spec=std::exp(-std::pow((reflected+.37f)*5.0f,2.f));
    float rim=std::pow(std::clamp(1.f+dot,0.f,1.f),3.f);
    float diffuse=.52f+.35f*(1.f-ny);
    float env=sky*24.f+spec*35.f+rim*23.f;
    if(k==0){diffuse*=.64f;env*=1.17f;}
    if(m==1){diffuse*=.43f;env*=.32f;}
    if(m==2){diffuse*=.56f;env=25.f+env*1.67f;}
    if(m==3)env*=1.52f;
    if(m==4){diffuse*=.44f;env*=.15f;}
    if(k==3){diffuse=.35f;env=17.f+env*1.51f;}
    int x0=std::max(0,(int)std::ceil(std::min({a.x,b.x,c.x})));
    int y0=std::max(0,(int)std::ceil(std::min({a.y,b.y,c.y})));
    int x1=std::min(cols-1,(int)std::floor(std::max({a.x,b.x,c.x})));
    int y1=std::min(rows-1,(int)std::floor(std::max({a.y,b.y,c.y})));
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++) {
      float s=((x-a.x)*yc-(y-a.y)*xc)/det,t=((y-a.y)*xb-(x-a.x)*yb)/det;
      float r=1.f-s-t;
      if(std::min({r,s,t})<-.00001f)continue;
      int j=y*cols+x;
      s/=b.z;t/=c.z;r/=a.z;
      float iz=s+t+r;
      if(iz<=depth[j])continue;
      depth[j]=iz;
      auto u=(int)((r*a.u+s*b.u+t*c.u)/iz);
      auto v=(int)((r*a.v+s*b.v+t*c.v)/iz);
      auto tex=src+3*(v*stride+u);
      float wear=.95f+.065f*std::sin(u*1.35f+v*.41f);
      for(int ch=0;ch<3;++ch) {
        float color=tex[ch]*diffuse*wear+env*(1.06f-ch*.058f);
        out[4*j+ch]=(unsigned char)std::clamp(color,10.f,222.f);
      }
      out[4*j+3]=255;
    }
  }
}
