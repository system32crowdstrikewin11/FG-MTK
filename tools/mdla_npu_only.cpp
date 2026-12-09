#include "fgmtk_model.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <numeric>
#include <vector>
struct NeuronModel; struct NeuronCompilation; struct NeuronExecution; struct NeuronDevice;
struct NeuronOperandType { int32_t t; uint32_t dc; const uint32_t* d; float s; int32_t zp; };
int main(int argc, char** argv) {
    FgModelSpec spec;
    if (!FgModelSpec::loadFromFile(argc > 1 ? argv[1] : "/data/local/tmp/ifnet_lite_480x270.fgbin", spec) || !spec.isGraph) return 1;
    void* lib = dlopen("/vendor/lib64/mt6897/libneuron_adapter_mgvi.so", RTLD_NOW | RTLD_LOCAL);
    auto getCnt=(int(*)(uint32_t*))dlsym(lib,"Neuron_getDeviceCount");
    auto getDev=(int(*)(uint32_t,NeuronDevice**))dlsym(lib,"Neuron_getDevice");
    auto getNm=(int(*)(const NeuronDevice*,const char**))dlsym(lib,"NeuronDevice_getName");
    auto mCre=(int(*)(NeuronModel**))dlsym(lib,"NeuronModel_create");
    auto mOpnd=(int(*)(NeuronModel*,const NeuronOperandType*))dlsym(lib,"NeuronModel_addOperand");
    auto mVal=(int(*)(NeuronModel*,int32_t,const void*,size_t))dlsym(lib,"NeuronModel_setOperandValue");
    auto mOp=(int(*)(NeuronModel*,int32_t,uint32_t,const uint32_t*,uint32_t,const uint32_t*))dlsym(lib,"NeuronModel_addOperation");
    auto mIO=(int(*)(NeuronModel*,uint32_t,const uint32_t*,uint32_t,const uint32_t*))dlsym(lib,"NeuronModel_identifyInputsAndOutputs");
    auto mFin=(int(*)(NeuronModel*))dlsym(lib,"NeuronModel_finish");
    auto cCre=(int(*)(const NeuronModel*,const NeuronDevice* const*,uint32_t,NeuronCompilation**))dlsym(lib,"NeuronCompilation_createForDevices");
    auto cPref=(int(*)(NeuronCompilation*,int32_t))dlsym(lib,"NeuronCompilation_setPreference");
    auto cPrio=(int(*)(NeuronCompilation*,int32_t))dlsym(lib,"NeuronCompilation_setPriority");
    auto cFin=(int(*)(NeuronCompilation*))dlsym(lib,"NeuronCompilation_finish");
    auto eCre=(int(*)(NeuronCompilation*,NeuronExecution**))dlsym(lib,"NeuronExecution_create");
    auto eBoost=(int(*)(NeuronExecution*,uint8_t))dlsym(lib,"NeuronExecution_setBoostHint");
    auto eIn=(int(*)(NeuronExecution*,int32_t,const NeuronOperandType*,const void*,size_t))dlsym(lib,"NeuronExecution_setInput");
    auto eOut=(int(*)(NeuronExecution*,int32_t,const NeuronOperandType*,void*,size_t))dlsym(lib,"NeuronExecution_setOutput");
    auto eRun=(int(*)(NeuronExecution*))dlsym(lib,"NeuronExecution_compute");
    NeuronDevice* mdla=nullptr; uint32_t cnt=0; getCnt(&cnt);
    for(uint32_t i=0;i<cnt;++i){NeuronDevice* d=nullptr;const char* nm="";getDev(i,&d);getNm(d,&nm);if(nm&&!std::strcmp(nm,"mtk-mdla"))mdla=d;}
    NeuronModel* m=nullptr; mCre(&m); uint32_t nid=0;
    auto addT=[&](uint32_t h,uint32_t w,uint32_t c){uint32_t dm[4]={1,h,w,c};NeuronOperandType t{8,4,dm,0,0};mOpnd(m,&t);return nid++;};
    auto addI=[&](int32_t v){NeuronOperandType t{1,0,nullptr,0,0};mOpnd(m,&t);uint32_t k=nid++;mVal(m,k,&v,4);return k;};
    uint32_t inIdx=addT(spec.inH,spec.inW,spec.inC);
    std::vector<uint32_t> tOp(spec.ops.size()+1,0), tCh(spec.ops.size()+1,0); tOp[0]=inIdx; tCh[0]=spec.inC;
    for(size_t i=0;i<spec.ops.size();++i){
        const auto& op=spec.ops[i]; const auto& d=op.desc; uint32_t o=0;
        if(d.opType==FG_OP_CONV2D){
            uint32_t fd[4]={d.outC,d.p0,d.p0,tCh[d.in0]};NeuronOperandType ft{8,4,fd,0,0};mOpnd(m,&ft);uint32_t fi=nid++;
            mVal(m,fi,op.weightsFp16.data(),op.weightsFp16.size()*2);
            uint32_t bd[1]={d.outC};NeuronOperandType bt{8,1,bd,0,0};mOpnd(m,&bt);uint32_t bi=nid++;
            mVal(m,bi,op.biasFp16.data(),op.biasFp16.size()*2);
            uint32_t ins[7]={tOp[d.in0],fi,bi,addI(d.p2),addI(d.p1),addI(d.p1),addI(d.p3)};
            o=addT(d.outH,d.outW,d.outC); mOp(m,3,7,ins,1,&o);
        }else if(d.opType==FG_OP_PRELU){
            uint32_t ad[1]={d.outC};NeuronOperandType at{8,1,ad,0,0};mOpnd(m,&at);uint32_t ai=nid++;
            mVal(m,ai,op.weightsFp16.data(),op.weightsFp16.size()*2);
            uint32_t ins[2]={tOp[d.in0],ai}; o=addT(d.outH,d.outW,d.outC); mOp(m,71,2,ins,1,&o);
        }else if(d.opType==FG_OP_ADD){
            uint32_t ins[3]={tOp[d.in0],tOp[d.in1],addI(d.p3)}; o=addT(d.outH,d.outW,d.outC); mOp(m,0,3,ins,1,&o);
        }else if(d.opType==FG_OP_D2S){
            uint32_t ins[2]={tOp[d.in0],addI(d.p0)}; o=addT(d.outH,d.outW,d.outC); mOp(m,5,2,ins,1,&o);
        }else if(d.opType==FG_OP_CONCAT){
            uint32_t ins[3]={tOp[d.in0],tOp[d.in1],addI(d.p0)}; o=addT(d.outH,d.outW,d.outC); mOp(m,2,3,ins,1,&o);
        }
        tOp[i+1]=o; tCh[i+1]=d.outC;
    }
    mIO(m,1,&inIdx,1,&tOp.back()); mFin(m);
    NeuronCompilation* c=nullptr; cCre(m,&mdla,1,&c); cPref(c,2); cPrio(c,110); cFin(c);
    NeuronExecution* e=nullptr; eCre(c,&e); eBoost(e,100);
    std::vector<uint16_t> inB(spec.inW*spec.inH*spec.inC,0x3800), outB(spec.outW*spec.outH*spec.outC,0);
    eIn(e,0,nullptr,inB.data(),inB.size()*2); eOut(e,0,nullptr,outB.data(),outB.size()*2);
    for(int i=0;i<15;++i) eRun(e);
    std::vector<double> ms(100);
    for(int i=0;i<100;++i){auto t0=std::chrono::steady_clock::now();eRun(e);auto t1=std::chrono::steady_clock::now();ms[i]=std::chrono::duration<double,std::milli>(t1-t0).count();}
    std::sort(ms.begin(),ms.end());
    std::printf("Pure MDLA 5.0 (%ux%u) -> avg: %.3f ms | min: %.3f ms | p95: %.3f ms\n",
                spec.inW,spec.inH,std::accumulate(ms.begin(),ms.end(),0.0)/ms.size(),ms.front(),ms[95]);
    return 0;
}
