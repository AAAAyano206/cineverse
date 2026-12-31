// CPU reference rasterizer for the 011 visibility experiment. No training or baked images.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

struct V {
    double x,y,z;
    double dot(V q) const { return x*q.x+y*q.y+z*q.z; }
    V operator*(double s) const { return {x*s,y*s,z*s}; }
    V operator+(V q) const { return {x+q.x,y+q.y,z+q.z}; }
    V operator-(V q) const { return {x-q.x,y-q.y,z-q.z}; }
    V unit() const { return *this*(1/std::max(1e-15,std::sqrt(dot(*this)))); }
};
static V read3(const double* a){return {a[0],a[1],a[2]};}
static V rotate(const double* a,V v){return {read3(a).dot(v),read3(a+3).dot(v),read3(a+6).dot(v)};}
static V transpose(const double* a,V v){return read3(a)*v.x+read3(a+3)*v.y+read3(a+6)*v.z;}
static double sat(double x){return std::clamp(x,0.,1.);}
static double band(double v, double width) {return std::exp(-v*v/(width*width));}

// World-space fixed softboxes. Approximate display-referred studio shading for both arms.
static V shade(const double* p,V n,V eye){
    double facing=n.dot(eye);
    V r=n*(2*facing)-eye;
    double g=1-p[18], f=std::pow(1-sat(facing),4.);
    V base=read3(p+15);
    int part=int(p[19]);
    double w=.045+.23*(1-g);
    double key=std::max(0.,n.dot({.36,.48,.80}));
    double soft=std::max(0.,n.dot({-.82,-.48,.31}));
    double fill=.56+.14*n.z+.43*key+.17*soft;
    double env=.18+.20*r.z+.22*std::tanh(11*(r.z-.05))
        +.68*band(r.z-.47-.15*r.x,w)*sat(.6+.8*r.y)
        +.71*band(r.x+.57,w)*sat(.9-r.y)*sat(r.z+.35)
        +.83*band(r.z-.84,w*.76)*sat(.45-r.y)
        +.30*band(r.z+.23,w*.62);
    double highlight=std::pow(sat(r.dot({.36,.48,.80})),12+180*g);
    double amount=.04+.27*g*g+f*.35;
    if(part==3) amount=.45+.38*f;
    if(part==5 || part==6) amount*=1.17;
    if(facing<0) return base*.40;
    return base*fill+V{.87,.95,1.}*(std::max(0.,env)*amount)+V{1.,.97,.88}*(.6*g*highlight);
}

struct Ellipse{
    int id,x0,x1,y0,y1;
    float d,u,v,a,b,c,red,green,blue,opacity;
};
// p[20] = XYZ, row-major covariance, unit normal, RGB, roughness, part.
// camera[15] = eye, screen right, screen down, optical axis, fx, cx, cy.
// The Jacobian is pulled into object space: (J V R) C (J V R)^T.
// Color is premultiplied. Transmittance and peak influence are measured before compositing.
extern "C" void raster(int n,const double* p,const double* pose,const double* cam,
    int width,int height,const unsigned char* keep,float* rgba,float* peaks,int* winner){
    V origin=read3(pose+9), eye=read3(cam), x=read3(cam+3), y=read3(cam+6), z=read3(cam+9);
    std::vector<Ellipse> e;
    e.reserve(n);
    for(int i=0;i<n;i++){
        if(!keep[i])continue;
        const double* q=p+20*i;
        V delta=rotate(pose,read3(q))+(origin-eye);
        double d=z.dot(delta);
        if(d<.05) continue;
        double k=cam[12]/d, s=x.dot(delta)/d, t=y.dot(delta)/d;
        double u=cam[13]+cam[12]*s, v=cam[14]+cam[12]*t;
        V j=transpose(pose,(x-z*s)*k), h=transpose(pose,(y-z*t)*k);
        V cj=rotate(q+3,j), ch=rotate(q+3,h);
        double a=j.dot(cj)+.25, b=j.dot(ch), c=h.dot(ch)+.25, det=a*c-b*b;
        double rx=3*std::sqrt(a), ry=3*std::sqrt(c);
        int x0=std::max(0,int(std::ceil(u-rx))), x1=std::min(width-1,int(std::floor(u+rx)));
        int y0=std::max(0,int(std::ceil(v-ry))), y1=std::min(height-1,int(std::floor(v+ry)));
        if(x0>x1||y0>y1||!(det>0))continue;
        // Negative part is a measured field. Its color is evaluated in capture coordinates.
        bool scan=q[19]<0;
        V rgb=peaks ? V{0,0,0} : scan ? read3(q+15) :
                shade(q,rotate(pose,read3(q+12)),delta.unit()*-1.);
        e.push_back({i,x0,x1,y0,y1,float(d),float(u),float(v),float(c/det),float(-2*b/det),
                     float(a/det),float(rgb.x),float(rgb.y),float(rgb.z),scan?float(q[18]):.96f});
    }
    std::sort(e.begin(),e.end(),[](const Ellipse& a,const Ellipse& b){
        return a.d==b.d ? a.id<b.id : a.d<b.d;
    });
    std::vector<float> best(winner ? width*height : 0,0.f);
    for(const auto& v:e){
        float peak=0;
        for(int row=v.y0;row<=v.y1;row++){
            float dy=row-v.v, lin=v.b*dy, off=v.c*dy*dy;
            for(int col=v.x0;col<=v.x1;col++){
                int j=row*width+col;
                float* pixel=rgba+4*j;
                if(pixel[3]>.997f) continue;
                float dx=col-v.u, r2=(v.a*dx+lin)*dx+off;
                if(r2>9.f)continue;
                float alpha=(1-pixel[3])*v.opacity*std::exp(-.5f*r2);
                peak=std::max(peak,alpha);
                if(winner && alpha>best[j]){best[j]=alpha;winner[j]=v.id;}
                pixel[0]+=alpha*v.red; pixel[1]+=alpha*v.green; pixel[2]+=alpha*v.blue;
                pixel[3]+=alpha;
            }
        }
        if(peaks)peaks[v.id]=std::max(peaks[v.id],peak);
    }
}
