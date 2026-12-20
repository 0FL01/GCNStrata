#pragma once
// Optional per-position dumps in the format of tools/nemo_oracle.
const char* trace = std::getenv("NEMO_TRACE");
void dump(int pos, const char* tag, int idx, const float* p, int n, hipStream_t s) {
    if (!trace) return;
    char name[80];
    if (idx<0) snprintf(name,sizeof name,"/p%03d_%s.f32",pos,tag);
    else snprintf(name,sizeof name,"/p%03d_%s%02d.f32",pos,tag,idx);
    std::vector<float> v(n);
    HIP_OK(hipStreamSynchronize(s));
    HIP_OK(hipMemcpy(v.data(),p,n*4,hipMemcpyDeviceToHost));
    std::ofstream out(std::string(trace)+name,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.write(reinterpret_cast<char*>(v.data()),n*4);
    out.close();
}
