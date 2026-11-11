#include "strata/core/remote_experts.hpp"
strata::core::RemoteExperts* g_probe = nullptr;
int probe_size() { return (int) sizeof(strata::core::RemoteExperts); }
