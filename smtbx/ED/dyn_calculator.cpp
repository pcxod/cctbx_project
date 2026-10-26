#include <smtbx/ED/dyn_calculator.h>
#include <smtbx/ED/dyn_calculator_def.h>
#include <smtbx/ED/dyn_calculator_2013.h>
#include <smtbx/ED/dyn_calculator_2015.h>

using namespace smtbx::ED;

template <typename FloatType>
smtbx::ED::dyn_calculator_factory<FloatType>::dyn_calculator_factory(int type,
  int absorption)
  : type(type), absorption(absorption)
{
  SMTBX_ASSERT(absorption >= 0 && absorption <= 2);
  // its derivatives (math_utils::calc_dS_dx_1) take real eigenvalues
  if (absorption != 0 && type == DYN_CALCULATOR_2013) {
    SMTBX_ERROR("Absorption needs the default or the 2015 matrix");
  }
}

template <typename FloatType>
boost::shared_ptr<a_dyn_calculator<FloatType> > smtbx::ED::dyn_calculator_factory<FloatType>::make(
  const af::shared<miller::index<> >& indices,
  const cmat_t& mat_Ug,
  const cart_t& K,
  const mat3_t& RMf,
  const cart_t& N,
  FloatType thickness) const
{
  typedef boost::shared_ptr<a_dyn_calculator<FloatType> > ptr_t;
  ptr_t rv;
  switch (type) {
  case DYN_CALCULATOR_DEFAULT:
    rv = ptr_t(new dyn_calculator_def<FloatType>(indices, mat_Ug, K, RMf, N, thickness));
    break;
  case DYN_CALCULATOR_2013:
    rv = ptr_t(new dyn_calculator_2013<FloatType>(indices, mat_Ug, K, RMf, N, thickness));
    break;
  case DYN_CALCULATOR_2015:
    rv = ptr_t(new dyn_calculator_2015<FloatType>(indices, mat_Ug, K, RMf, N, thickness));
    break;
  default:
    SMTBX_ERROR("Unknown DYN_CALCULATOR request");
  }
  rv->absorption = absorption;
  return rv;
}

template <typename FloatType>
boost::shared_ptr<a_dyn_calculator<FloatType> > smtbx::ED::dyn_calculator_factory<FloatType>::make(
  const af::shared<miller::index<> >& indices,
  const cart_t& K, const cart_t& N,
  FloatType thickness) const
{
  typedef boost::shared_ptr<a_dyn_calculator<FloatType> > ptr_t;
  ptr_t rv;
  switch (type) {
  case DYN_CALCULATOR_DEFAULT:
    rv = ptr_t(new dyn_calculator_def<FloatType>(indices, K, N, thickness));
    break;
  case DYN_CALCULATOR_2013:
    rv = ptr_t(new dyn_calculator_2013<FloatType>(indices, K, N, thickness));
    break;
  case DYN_CALCULATOR_2015:
    rv = ptr_t(new dyn_calculator_2015<FloatType>(indices, K, N, thickness));
    break;
  default:
    SMTBX_ERROR("Unknown DYN_CALCULATOR request");
  }
  rv->absorption = absorption;
  return rv;
}

template class smtbx::ED::dyn_calculator_factory<double>;
