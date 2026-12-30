// 视图融合、候选关系特征与树模型求值。对应 fusion8.dll。
// WBF and local evidence for binary detectors. Input ordered by class, then score.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
extern "C" int __stdcall DllMain(void*, unsigned long,void*) { return 1; }
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
static inline float iou(const float*a,const float*b){
 float w=std::min(a[2],b[2])-std::max(a[0],b[0]);
 if(w<=0)return 0;
 float h=std::min(a[3],b[3])-std::max(a[1],b[1]);
 if(h<=0)return 0;
 float ab=w*h;return ab/std::max((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-ab,1e-8f);
}
struct Cluster{
 float box[4],sum,peak,weight;int cl,mask;
};
static int cluster(const float*x,int n,int views,int mode,float person,float vehicle,float power,float agree,float*out,int*index){
 Cluster *all=(Cluster*)std::malloc(sizeof(Cluster)*(n+1)); if(!all)return -1;int count=0;
 int start=0;
 for(int i=0;i<n;i++){
  const float*r=x+7*i;
  int cl=int(r[5]),bit=1<<int(r[6]);float s=r[4],q=power==1?s:std::pow(s,power);
  if(count&&all[count-1].cl!=cl)start=count;
  float cut=cl==0?person:vehicle;
  int pick=-1;float best=-1;
  for(int j=start;j<int(count);j++){
    Cluster &c=all[j];
    if(mode==2&&(c.mask&bit))continue;
    float t=iou(r,c.box);
    if(t>=cut&&t>best){pick=j;best=t;if(!mode)break;}
  }
  if(index)index[2*(pick<0?count:pick)+int(r[6])]=i;
  if(pick<0){
    Cluster c;std::memcpy(c.box,r,4*sizeof(float));c.sum=c.peak=s;c.weight=q;c.mask=bit;c.cl=cl;all[count++]=c;
  }else{
    Cluster &c=all[pick];
    for(int k=0;k<4;k++)c.box[k]=(c.box[k]*c.weight+r[k]*q)/(c.weight+q);
    c.weight+=q;c.sum+=s;c.mask|=bit;
  }
 }
 for(int i=0;i<count;i++){ Cluster &c=all[i];
    std::memcpy(out,c.box,4*sizeof(float));out[4]=agree*(c.sum/views)+(1-agree)*c.peak;
    out[5]=float(c.cl);out+=6;
 }
 std::free(all);return count;
}
// Context features depend on detections alone, no frame identifiers, no ground truth.
API void describe(const float*x,int n,int v,const float*y,int m,int H,int W,float*out){
 for(int i=0;i<m;i++,out+=32){
    const float*r=y+6*i;
    float w=r[2]-r[0],h=r[3]-r[1],area=w*h,cx=(r[0]+r[2])/2,cy=(r[1]+r[3])/2;
    float scale=std::min(1920.f/W,1280.f/H);
    float conf[4]={},ov[4]={},top[4]={};
    for(int j=0;j<n;j++){
      const float*b=x+j*7;
      if(b[5]!=r[5])continue;
      float t=iou(r,b);
      int id=int(b[6]);
      if(t>ov[id]){ov[id]=t;conf[id]=b[4];}
      top[id]=std::max(top[id],t*b[4]);
    }
    out[0]=r[4];out[1]=w/std::max(1.f,h);out[2]=w*scale;out[3]=h*scale;
    out[4]=std::min(std::min(r[0],W-r[2])/w,std::min(r[1],H-r[3])/h);
    float avg=0,avg2=0;
    out[6]=1;out[11]=1;
    for(int j=0;j<v;j++){
      float p=conf[j]*(ov[j]>.25f);
      avg+=p/v;avg2+=p*p/v;
      out[5]=std::max(out[5],p);out[6]=std::min(out[6],p);
      out[7]+=top[j]/v;out[8]+=(ov[j]>.50f&&p>.04f)?1.f/v:0;
      out[9]+=ov[j]/v;out[10]+=p*ov[j]/v;out[11]=std::min(out[11],ov[j]);
    }
    out[12]=avg;out[13]=std::sqrt(std::max(0.f,avg2-avg*avg));
    out[14]=out[12]/(out[5]+.00001f);
    double nw=0,nh=0,ns=0,nearW=0,nearH=0;
    for(int j=0;j<m;j++){
      const float*b=y+j*6;if(i==j)continue;
      float dx=(b[0]+b[2])*.5f-cx,dy=(b[1]+b[3])*.5f-cy;
      float d=(dx*dx+dy*dy)/std::max(area,1.f),t=iou(r,b),s=b[4];
      if(b[5]!=r[5]){out[15]=std::max(out[15],t*s);out[16]=std::max(out[16],s/(1.f+.04f*d));continue;}
      out[17]=std::max(out[17],t*s);
      if(s>r[4])out[18]=std::max(out[18],t);
      if(d<1)out[19]=std::max(out[19],s);
      if(d<16)out[20]+=s;
      if(d<100)out[21]+=s;
      out[22]=std::max(out[22],s/(1.f+.05f*d));
      if(s<.05f)continue;
      float a=b[2]-b[0],z=b[3]-b[1];
      float same=std::min(w,a)/std::max(w,a)*std::min(h,z)/std::max(h,z);
      out[23]=std::max(out[23],same*s/(1.f+.01f*d));
      out[24]=std::max(out[24],same*s);
      if(d<64)out[25]+=same*s;
      float weight=s*s/(1.f+.08f*d);
      ns+=weight;nw+=weight*a;nh+=weight*z;
      nearW+=s*s;nearH+=s*s*z;
    }
    out[26]=ns;out[27]=nw/(ns*w+.0001);out[28]=nh/(ns*h+.0001);
    out[29]=nearH/(nearW*h+.0001);out[30]=nearW;
    out[31]=out[5]-out[22];
 }
}


API int combine(const float*x,int n,int views,int mode,float person,float vehicle,float power,float agree,float*out){
 return cluster(x,n,views,mode,person,vehicle,power,agree,out,NULL);
}
API int pair_index(const float*x,int n,float*out,int*index){
 return cluster(x,n,2,2,.60f,.65f,1.f,1.f,out,index);
}
// Dense LightGBM trees, <= comparisons and finite numeric features only.
API void infer_trees(const float*x,int n,int width,const double*nodes,int roots,int cols,double*pred){
 for(int i=0;i<n;i++,x+=width,pred+=cols){
   for(int t=0;t<roots;t++){
     const double*r=nodes+t*4;
     while(r[0]>=0)r=nodes+4*int(r[(x[int(r[0])]<=r[1])?2:3]);
     pred[int(r[2])]+=r[1];
   }
 }
}
