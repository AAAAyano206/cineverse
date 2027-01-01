// Single-thread pinhole mesh raster, perspective-correct UVs and nearest depth.
#include <cmath>
#include <algorithm>
struct V { float x,y,z,u,v; };
extern "C" void draw340(const V* xyz,int rows,int cols,int h,int w,float* uv,float* zi) {
  auto tri=[&](const V& a,const V& b,const V& c) {
    float xb=b.x-a.x, yb=b.y-a.y, xc=c.x-a.x, yc=c.y-a.y;
    float det=xb*yc-xc*yb;
    if(std::abs(det)<.00001f || a.z<=0 || b.z<=0 || c.z<=0) return;
    float k=1.f/det;
    int x0=std::max(0,(int)std::ceil(std::min({a.x,b.x,c.x})));
    int x1=std::min(w-1,(int)std::floor(std::max({a.x,b.x,c.x})));
    int y0=std::max(0,(int)std::ceil(std::min({a.y,b.y,c.y})));
    int y1=std::min(h-1,(int)std::floor(std::max({a.y,b.y,c.y})));
    for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++) {
        float p=((x-a.x)*yc-(y-a.y)*xc)*k;
        float q=((y-a.y)*xb-(x-a.x)*yb)*k;
        float s=1.f-p-q;
        if(p<-.00002f||q<-.00002f||s<-.00002f) continue;
        p/=b.z; q/=c.z; s/=a.z;
        float z=s+p+q; int i=y*w+x;
        if(z<zi[i]) continue;
        zi[i]=z;
        uv[i*2]=(s*a.u+p*b.u+q*c.u)/z;
        uv[i*2+1]=(s*a.v+p*b.v+q*c.v)/z;
    }
  };
  for(int y=0;y+1<rows;y++)for(int x=0;x+1<cols;x++){
      int i=y*cols+x;
      tri(xyz[i],xyz[i+1],xyz[i+cols]);
      tri(xyz[i+1],xyz[i+1+cols],xyz[i+cols]);
  }
}
