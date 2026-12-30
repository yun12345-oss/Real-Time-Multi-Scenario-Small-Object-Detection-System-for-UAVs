// GPU 筛选后的人车候选解码、同类抑制、P2 关联与坐标还原。对应 sparse.dll。
// Greedy NMS for sorted main and P2 proposals. Export accepts packed float32 rows.
#include <cmath>
#include <algorithm>
#include <cstring>
extern "C" int __stdcall DllMain(void*, unsigned long,void*) { return 1; }
#define API extern "C" __declspec(dllexport)
struct Box {float x,y,r,b,s,c,f[8];};
static_assert(sizeof(Box)==14*sizeof(float),"layout");
inline float iou(const Box &a,const Box &b){
    float x=std::min(a.r,b.r)-std::max(a.x,b.x);
    if(x<=0)return 0;
    float y=std::min(a.b,b.b)-std::max(a.y,b.y);
    if(y<=0)return 0;
    float ab=x*y;
    return ab/std::max((a.r-a.x)*(a.b-a.y)+(b.r-b.x)*(b.b-b.y)-ab,1.e-8f);
}
inline float limit(float x,float hi){return std::min(hi,std::max(0.f,x));}
int select_boxes(const float* data,int count,int max_n,Box *dst,bool aux) {
    int n=0;
    for(int i=0;i<count && n<max_n;i++,data+=6){
        Box a={};std::memcpy(&a,data,6*sizeof(float));
        bool ok=true;
        for(int j=0;j<n;j++){
            if(!aux && dst[j].c!=a.c)continue;
            if(iou(a,dst[j])>(aux?.5f:.55f)){ok=false;break;}
        }
        if(ok)dst[n++]=a;
    }
    return n;
}
API int decode(const float* data,float l,float t,float scale,int H,int W,Box* output){
    Box all[820],tmp[500];
    int n=select_boxes(data,5000,500,all,false);
    Box* ext=all+n;
    int m=select_boxes(data+30000,1000,320,ext,true);
    for(int j=0;j<m;j++){ext[j].f[0]=1;ext[j].f[2]=ext[j].s;}
    for(int i=0;i<n;i++){
        Box &a=all[i];float v=0;int k=0;
        a.f[1]=a.s;
        if(a.c>=2)continue;
        for(int j=0;j<m;j++){
            float z=iou(a,ext[j]);
            ext[j].f[3]=std::max(ext[j].f[3],z);
            if(z>v){k=j;v=z;}
        }
        a.f[3]=v;
        if(v<=.1f)continue;
        const Box &b=ext[k];a.f[2]=b.s;
        float w=std::max(a.r-a.x,1.f),h=std::max(a.b-a.y,1.f);
        float dx=b.x-a.x,dy=b.y-a.y,dr=b.r-a.r,db=b.b-a.b;
        a.f[4]=(dx+dr)*.5f/w;a.f[5]=(dy+db)*.5f/h;
        a.f[6]=(dr-dx)/w;a.f[7]=(db-dy)/h;
        for(int j=4;j<8;j++)a.f[j]=std::max(-2.f,std::min(2.f,a.f[j]));
        if(v>.55f){
            float gain=.25f*b.s/std::max(.01f,a.s+b.s);
            a.x+=gain*dx;a.y+=gain*dy;a.r+=gain*dr;a.b+=gain*db;
        }
        if(v>.4f)a.s+=.25f*(1-a.s)*b.s;
    }
    for(int j=0;j<m;j++)ext[j].s*=ext[j].f[3]>.45f?0.f:.25f;
    for(int i=1;i<n+m;i++){
        Box a=all[i];
        int j=i;
        while(j>0 && all[j-1].s<a.s){all[j]=all[j-1];j--;}
        all[j]=a;
    }
    int count=0,kept=0;
    for(int i=0;i<n+m && count<500;i++){
        Box a=all[i];
        if(a.s<.00125f)break;
        bool ok=true;
        for(int j=0;j<count;j++)if(tmp[j].c==a.c && iou(tmp[j],a)>.55f){ok=false;break;}
        if(!ok)continue;
        tmp[count++]=a;
        a.x=limit((a.x-l)/scale,W);a.r=limit((a.r-l)/scale,W);
        a.y=limit((a.y-t)/scale,H);a.b=limit((a.b-t)/scale,H);
        a.c=a.c>=2?1:0;
        if(a.r<=a.x||a.b<=a.y)continue;
        for(int j=0;j<kept;j++)if(output[j].c==a.c && iou(output[j],a)>.55f){ok=false;break;}
        if(ok)output[kept++]=a;
    }
    return kept;
}
