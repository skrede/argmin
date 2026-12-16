#ifndef HPP_GUARD_ARGMIN_DETAIL_DYNAMIC_SCRATCH_H
#define HPP_GUARD_ARGMIN_DETAIL_DYNAMIC_SCRATCH_H

#include "argmin/types.h"

namespace argmin::detail
{

// Storage a dynamic-size step reuses for the locals it would otherwise allocate on every call. A fixed-size step keeps
// fresh stack locals, which never allocate: reuse returns a new value there, and the empty specialization leaves the
// fixed-size state's layout, and with it the step's rounding, unchanged.
template <typename Storage, int N>
class dynamic_scratch
{
public:
    template <typename T>
    T& reuse(T Storage::* member)
    {
        return m_storage.*member;
    }

    template <typename... Sizes>
    void resize(Sizes... sizes)
    {
        m_storage.resize(sizes...);
    }

private:
    Storage m_storage;
};

template <typename Storage, int N>
    requires(N != argmin::dynamic_dimension)
class dynamic_scratch<Storage, N>
{
public:
    template <typename T>
    T reuse(T Storage::*)
    {
        return T{};
    }

    template <typename... Sizes>
    void resize(Sizes...)
    {
    }
};

}

#endif
