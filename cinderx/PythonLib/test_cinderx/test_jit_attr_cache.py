# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-unsafe

import asyncio
import gc
import importlib

# Pre-loaded so ModuleAttrPinTests._import's invalidate_caches() below never
# triggers a fresh import while sys.modules is swapped out.
import importlib.metadata
import subprocess
import sys
import types
import unittest
import warnings
import weakref
from dataclasses import dataclass, FrozenInstanceError
from textwrap import dedent
from unittest.mock import patch

import cinderx
import cinderx.jit
import cinderx.test_support as cinder_support
from cinderx.test_support import (
    CinderXTestCase,
    passIf,
    passUnless,
    skip_if_ft,
    skip_if_prefork,
)

from .common import failUnlessHasOpcodes
from .test_compiler.test_strict.test_loader import base_sandbox, sandbox


TPFLAGS_MANAGED_DICT: int = 1 << 4
TPFLAGS_IMMUTABLETYPE: int = 1 << 8


def nothing():
    return 0


class Caller:
    """A callable that is not a descriptor (no __get__), used to exercise
    class-variable caching in LoadMethodCache."""

    def __init__(self, value):
        self.value = value

    def __call__(self):
        return self.value


@cinder_support.failUnlessJITCompiled
def get_meaning_of_life(obj):
    return obj.meaning_of_life()


@cinder_support.failUnlessJITCompiled
def call_done(obj):
    return obj.done()


@cinder_support.failUnlessJITCompiled
def call_static_with_arg(obj):
    return obj.compute(10)


@cinder_support.failUnlessJITCompiled
def call_fromkeys(obj):
    # `fromkeys` resolves to a classmethod_descriptor (a C-level classmethod)
    # when accessed via an instance.
    return obj.fromkeys([1, 2])


@cinder_support.failUnlessJITCompiled
def call_on_class(cls, obj):
    # `cls` isn't known to be a type at compile time, so this goes through
    # LoadMethodCache rather than LoadTypeMethodCache.
    return cls.method(obj)


@cinder_support.failUnlessJITCompiled
def call_on_class_no_args(cls):
    return cls.method()


@cinder_support.failUnlessJITCompiled
def call_name_on_class(cls, obj):
    return cls.__name__(obj)


@cinder_support.failUnlessJITCompiled
def call_mro_on_class(cls):
    return cls.mro()


@cinder_support.failUnlessJITCompiled
def object_setattr(base, obj, value):
    base.__setattr__(obj, "x", value)


class LoadMethodCacheTests(unittest.TestCase):
    def test_type_modified(self):
        class Oracle:
            def meaning_of_life(self):
                return 42

        obj = Oracle()
        # Uncached
        self.assertEqual(get_meaning_of_life(obj), 42)
        # Cached
        self.assertEqual(get_meaning_of_life(obj), 42)

        # Invalidate cache
        def new_meaning_of_life(x):
            return 0

        Oracle.meaning_of_life = new_meaning_of_life

        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_instance_attr_shadows_method_of_immutable_type(self):
        # Since 3.16, io.BytesIO is an immutable type whose instances keep
        # their attributes in inline values with shared keys. Shadowing a
        # method on one instance adds the name to those keys, which must
        # invalidate the cached method even though the type is immutable. Run
        # in a fresh process so the name isn't already in BytesIO's shared keys.
        source = """
            import io
            import cinderx.jit

            def call_readable(obj):
                return obj.readable()

            assert cinderx.jit.force_compile(call_readable)
            cached = io.BytesIO()
            assert call_readable(cached) and call_readable(cached)
            shadowed = io.BytesIO()
            shadowed.readable = lambda: False
            print(call_readable(shadowed), call_readable(cached))
        """
        result = subprocess.run(
            [sys.executable, "-c", dedent(source)],
            capture_output=True,
            encoding=cinder_support.ENCODING,
            env={
                **cinder_support.subprocess_env(),
                "CINDERX_JIT_COMPILE_N_CALLS": "2",
                "CINDERX_JIT_BACKGROUND_COMPILE": "0",
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "False True")

    def test_base_type_modified(self):
        class Base:
            def meaning_of_life(self):
                return 42

        class Derived(Base):
            pass

        obj = Derived()
        # Uncached
        self.assertEqual(get_meaning_of_life(obj), 42)
        # Cached
        self.assertEqual(get_meaning_of_life(obj), 42)

        # Mutate Base. Should propagate to Derived and invalidate the cache.
        def new_meaning_of_life(x):
            return 0

        Base.meaning_of_life = new_meaning_of_life

        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_second_base_type_modified(self):
        class Base1:
            pass

        class Base2:
            def meaning_of_life(self):
                return 42

        class Derived(Base1, Base2):
            pass

        obj = Derived()
        # Uncached
        self.assertEqual(get_meaning_of_life(obj), 42)
        # Cached
        self.assertEqual(get_meaning_of_life(obj), 42)

        # Mutate first base. Should propagate to Derived and invalidate the cache.
        def new_meaning_of_life(x):
            return 0

        Base1.meaning_of_life = new_meaning_of_life

        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_type_dunder_bases_reassigned(self):
        class Base1:
            pass

        class Derived(Base1):
            pass

        # No shadowing happens between obj{1,2} and Derived, thus the now
        # shadowing flag should be set
        obj1 = Derived()
        obj2 = Derived()
        obj2.meaning_of_life = nothing

        # Now obj2.meaning_of_life shadows Base.meaning_of_life
        class Base2:
            def meaning_of_life(self):
                return 42

        Derived.__bases__ = (Base2,)

        # Attempt to prime the cache
        self.assertEqual(get_meaning_of_life(obj1), 42)
        self.assertEqual(get_meaning_of_life(obj1), 42)
        # If flag is not correctly cleared when Derived.__bases__ is
        # assigned we will end up returning 42
        self.assertEqual(get_meaning_of_life(obj2), 0)

    def _make_obj(self):
        class Oracle:
            def meaning_of_life(self):
                return 42

        obj = Oracle()
        # Uncached
        self.assertEqual(get_meaning_of_life(obj), 42)
        # Cached
        self.assertEqual(get_meaning_of_life(obj), 42)
        return obj

    def test_instance_assignment(self):
        obj = self._make_obj()
        obj.meaning_of_life = nothing
        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_instance_dict_assignment(self):
        obj = self._make_obj()
        obj.__dict__["meaning_of_life"] = nothing
        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_instance_dict_replacement(self):
        obj = self._make_obj()
        obj.__dict__ = {"meaning_of_life": nothing}
        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_instance_dunder_class_assignment(self):
        obj = self._make_obj()

        class Other:
            pass

        other = Other()
        other.meaning_of_life = nothing
        other.__class__ = obj.__class__
        self.assertEqual(get_meaning_of_life(other), 0)

    def test_shadowcode_setattr(self):
        """sets attribute via shadow byte code, it should update the
        type bit for instance shadowing"""
        obj = self._make_obj()
        obj.foo = 42
        obj1 = type(obj)()
        obj1.other = 100

        def f(obj, set):
            if set:
                obj.meaning_of_life = nothing
            yield 42

        for _ in range(100):
            list(f(obj, False))
        list(f(obj, True))

        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_shadowcode_setattr_split(self):
        """sets attribute via shadow byte code on a split dict,
        it should update the type bit for instance shadowing"""
        obj = self._make_obj()

        def f(obj, set):
            if set:
                obj.meaning_of_life = nothing
            yield 42

        for _ in range(100):
            list(f(obj, False))
        list(f(obj, True))

        self.assertEqual(get_meaning_of_life(obj), 0)

    def _index_long(self):
        return (6).__index__()

    def test_call_wrapper_descriptor(self):
        self.assertEqual(self._index_long(), 6)

    @passUnless(
        asyncio.Future.__flags__ & TPFLAGS_MANAGED_DICT,
        "Future instances don't store attributes in inline values",
    )
    def test_load_method_shadowed_by_instance_of_immutable_type(self):
        # The C Future is an immutable type whose instances still take
        # attributes, stored in inline values.
        self.assertTrue(asyncio.Future.__flags__ & TPFLAGS_IMMUTABLETYPE)
        loop = asyncio.new_event_loop()
        self.addCleanup(loop.close)

        self.assertFalse(call_done(asyncio.Future(loop=loop)))
        fut = asyncio.Future(loop=loop)
        fut.done = Caller("instance")
        self.assertEqual(call_done(fut), "instance")


class LoadMethodStaticMethodTests(unittest.TestCase):
    """LoadMethodCache should support staticmethod descriptors found on the
    type. A staticmethod is unwrapped to its underlying callable, cached, and
    returned as a plain attribute -- the receiver is not bound as self.
    """

    def test_static_method_on_type(self):
        class Oracle:
            @staticmethod
            def meaning_of_life():
                return 42

        obj = Oracle()
        # Uncached, then cached. The receiver is not bound as self; if it were,
        # calling a zero-arg staticmethod would raise TypeError.
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)
        for _ in range(100):
            self.assertEqual(get_meaning_of_life(obj), 42)

    def test_static_method_not_bound(self):
        class Oracle:
            @staticmethod
            def compute(x):
                return x * 2

        obj = Oracle()
        # The argument is passed through directly; the receiver is not prepended
        # as self (otherwise compute would get two arguments).
        self.assertEqual(call_static_with_arg(obj), 20)
        self.assertEqual(call_static_with_arg(obj), 20)

    def test_static_method_inherited(self):
        class Base:
            @staticmethod
            def meaning_of_life():
                return 42

        class Derived(Base):
            pass

        obj = Derived()
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)

    def test_static_method_type_modified(self):
        class Oracle:
            @staticmethod
            def meaning_of_life():
                return 42

        obj = Oracle()
        # Cache the staticmethod.
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)

        # Replace with a different staticmethod; the cache must be invalidated.
        Oracle.meaning_of_life = staticmethod(lambda: 0)
        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_static_method_base_modified(self):
        class Base:
            @staticmethod
            def meaning_of_life():
                return 42

        class Derived(Base):
            pass

        obj = Derived()
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)

        # Mutating the base should propagate to Derived and invalidate the cache.
        Base.meaning_of_life = staticmethod(lambda: 0)
        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_static_method_replaced_with_instance_method(self):
        class Oracle:
            @staticmethod
            def meaning_of_life():
                return 42

        obj = Oracle()
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)

        # Replace the staticmethod with a regular (bound) method. The cache must
        # switch from an unbound to a bound result.
        Oracle.meaning_of_life = lambda self: 0
        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_static_method_shadowed_by_instance(self):
        class Oracle:
            @staticmethod
            def meaning_of_life():
                return 42

        obj = Oracle()
        # Cache the staticmethod first.
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)

        # A staticmethod is a non-data descriptor, so an instance attribute
        # shadows it.
        obj.meaning_of_life = nothing
        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_static_method_with_getattr_defined(self):
        """A staticmethod present on the type is returned directly, not routed
        through __getattr__, even when the type defines __getattr__."""

        class Oracle:
            @staticmethod
            def meaning_of_life():
                return 42

            def __getattr__(self, name):
                raise AttributeError(name)

        obj = Oracle()
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)
        for _ in range(100):
            self.assertEqual(get_meaning_of_life(obj), 42)


class LoadMethodClassVarTests(unittest.TestCase):
    """LoadMethodCache should cache class variables (non-descriptor attributes)
    found on the type, returning them as plain attributes (no self binding).
    """

    def test_class_var_callable(self):
        class Oracle:
            meaning_of_life = Caller(42)

        obj = Oracle()
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)
        for _ in range(100):
            self.assertEqual(get_meaning_of_life(obj), 42)

    def test_class_var_inherited(self):
        class Base:
            meaning_of_life = Caller(42)

        class Derived(Base):
            pass

        obj = Derived()
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)

    def test_class_var_modified(self):
        class Oracle:
            meaning_of_life = Caller(42)

        obj = Oracle()
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)

        # Replace the class var; the cache must be invalidated.
        Oracle.meaning_of_life = Caller(0)
        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_class_var_shadowed_by_instance(self):
        class Oracle:
            meaning_of_life = Caller(42)

        obj = Oracle()
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)

        # A class variable can be shadowed by an instance attribute.
        obj.meaning_of_life = nothing
        self.assertEqual(get_meaning_of_life(obj), 0)


class LoadMethodClassMethodTests(unittest.TestCase):
    """LoadMethodCache should cache class methods found on the type. Both a
    Python-level classmethod and a C-level classmethod_descriptor are unwrapped
    to their underlying callable, cached, and bound to the receiver's type (not
    the receiver itself) when called.
    """

    def test_class_method_on_type(self):
        class Oracle:
            @classmethod
            def meaning_of_life(cls):
                return 42

        obj = Oracle()
        # Uncached, then cached.
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)
        for _ in range(100):
            self.assertEqual(get_meaning_of_life(obj), 42)

    def test_class_method_binds_to_type(self):
        class Oracle:
            @classmethod
            def meaning_of_life(cls):
                return cls.__name__

        obj = Oracle()
        # cls is bound to the receiver's type, not the receiver.
        self.assertEqual(get_meaning_of_life(obj), "Oracle")
        self.assertEqual(get_meaning_of_life(obj), "Oracle")

    def test_class_method_binds_to_most_derived_type(self):
        class Base:
            @classmethod
            def meaning_of_life(cls):
                return cls.__name__

        class Derived(Base):
            pass

        # An inherited classmethod binds to the most-derived type of the
        # receiver. The two receiver types get independent cache entries.
        self.assertEqual(get_meaning_of_life(Base()), "Base")
        self.assertEqual(get_meaning_of_life(Derived()), "Derived")
        self.assertEqual(get_meaning_of_life(Base()), "Base")
        self.assertEqual(get_meaning_of_life(Derived()), "Derived")

    def test_class_method_passes_args_after_cls(self):
        class Oracle:
            @classmethod
            def compute(cls, x):
                return x * 2

        obj = Oracle()
        # The explicit argument follows the implicit cls.
        self.assertEqual(call_static_with_arg(obj), 20)
        self.assertEqual(call_static_with_arg(obj), 20)

    def test_class_method_type_modified(self):
        class Oracle:
            @classmethod
            def meaning_of_life(cls):
                return 42

        obj = Oracle()
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)

        # Replace with a different classmethod; the cache must be invalidated.
        Oracle.meaning_of_life = classmethod(lambda cls: 0)
        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_class_method_base_modified(self):
        class Base:
            @classmethod
            def meaning_of_life(cls):
                return 42

        class Derived(Base):
            pass

        obj = Derived()
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)

        # Mutating the base should propagate to Derived and invalidate the cache.
        Base.meaning_of_life = classmethod(lambda cls: 0)
        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_class_method_shadowed_by_instance(self):
        class Oracle:
            @classmethod
            def meaning_of_life(cls):
                return 42

        obj = Oracle()
        # Cache the classmethod first.
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)

        # A classmethod is a non-data descriptor, so an instance attribute
        # shadows it.
        obj.meaning_of_life = nothing
        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_class_method_with_getattr_defined(self):
        """A classmethod present on the type is returned directly, not routed
        through __getattr__, even when the type defines __getattr__."""

        class Oracle:
            @classmethod
            def meaning_of_life(cls):
                return 42

            def __getattr__(self, name):
                raise AttributeError(name)

        obj = Oracle()
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)
        for _ in range(100):
            self.assertEqual(get_meaning_of_life(obj), 42)

    def test_class_method_wrapping_non_function(self):
        """A classmethod wrapping a non-function callable is not cached, but is
        still dispatched correctly through the descriptor."""

        class Callable:
            def __call__(self, cls):
                return cls.__name__

        class Oracle:
            meaning_of_life = classmethod(Callable())

        obj = Oracle()
        self.assertEqual(get_meaning_of_life(obj), "Oracle")
        self.assertEqual(get_meaning_of_life(obj), "Oracle")
        for _ in range(100):
            self.assertEqual(get_meaning_of_life(obj), "Oracle")

    def test_classmethod_descriptor_on_builtin(self):
        """A C-level classmethod_descriptor (e.g. dict.fromkeys) accessed via an
        instance is cached and bound to the type."""

        obj = {}
        expected = {1: None, 2: None}
        self.assertEqual(call_fromkeys(obj), expected)
        self.assertEqual(call_fromkeys(obj), expected)
        for _ in range(100):
            self.assertEqual(call_fromkeys(obj), expected)


class LoadMethodGetAttrTests(unittest.TestCase):
    """LoadMethodCache should support types that define __getattr__.

    A method found on the type via normal lookup is cached as usual, even when
    the type defines __getattr__. When the method is absent from the type, the
    cache stores a NULL sentinel and dispatches to __getattr__ on each hit. The
    cache must be invalidated when __getattr__ or the method itself changes.
    """

    def test_method_cached_with_getattr_defined(self):
        """A real method is found via type lookup and cached, not routed
        through __getattr__, even though the type defines __getattr__."""

        class Oracle:
            def meaning_of_life(self):
                return 42

            def __getattr__(self, name):
                raise AttributeError(name)

        obj = Oracle()
        # Uncached, then cached.
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)
        # Exercise the cache thoroughly.
        for _ in range(100):
            self.assertEqual(get_meaning_of_life(obj), 42)

    def test_missing_method_dispatches_to_getattr(self):
        """When the method is absent from the type, __getattr__ supplies it.
        The NULL sentinel is cached and hits keep dispatching to __getattr__."""

        class Oracle:
            def __getattr__(self, name):
                if name == "meaning_of_life":
                    return lambda: 42
                raise AttributeError(name)

        obj = Oracle()
        # Uncached, then cached (NULL sentinel + __getattr__ dispatch).
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)
        for _ in range(100):
            self.assertEqual(get_meaning_of_life(obj), 42)

    def test_getattr_error_propagates(self):
        """If __getattr__ raises for a missing method, the error propagates
        on both the uncached and cached paths."""

        class Oracle:
            def __getattr__(self, name):
                raise AttributeError(name)

        obj = Oracle()
        with self.assertRaises(AttributeError):
            get_meaning_of_life(obj)
        # Cached NULL sentinel: __getattr__ is still invoked and still raises.
        with self.assertRaises(AttributeError):
            get_meaning_of_life(obj)

    def test_add_getattr_after_cache_populated(self):
        """Adding __getattr__ after a missing-method lookup was cached should
        invalidate the cache so the new __getattr__ services the miss."""

        class Oracle:
            pass

        obj = Oracle()
        # Populate the cache with a genuine miss (no __getattr__ yet).
        with self.assertRaises(AttributeError):
            get_meaning_of_life(obj)

        Oracle.__getattr__ = lambda self, name: (lambda: 0)
        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_remove_getattr_invalidates_null_cache(self):
        """Removing __getattr__ after the NULL sentinel was cached should
        invalidate the cache so the missing method raises again."""

        class Oracle:
            def __getattr__(self, name):
                return lambda: 7

        obj = Oracle()
        # Populate the NULL sentinel via __getattr__.
        self.assertEqual(get_meaning_of_life(obj), 7)
        self.assertEqual(get_meaning_of_life(obj), 7)

        del Oracle.__getattr__
        with self.assertRaises(AttributeError):
            get_meaning_of_life(obj)

    def test_define_method_after_getattr_cache_populated(self):
        """Defining the real method after the NULL sentinel was cached should
        invalidate the cache so the method is used instead of __getattr__."""

        class Oracle:
            def __getattr__(self, name):
                return lambda: -1

        obj = Oracle()
        # Cache the NULL sentinel -> __getattr__.
        self.assertEqual(get_meaning_of_life(obj), -1)
        self.assertEqual(get_meaning_of_life(obj), -1)

        Oracle.meaning_of_life = lambda self: 42
        self.assertEqual(get_meaning_of_life(obj), 42)


class LoadMethodGetAttributeTests(unittest.TestCase):
    """LoadMethodCache should support types with a custom __getattribute__.

    Such types can't be replicated by the cache's generic-lookup logic, so the
    cache stores a NULL sentinel and dispatches each hit through the type's own
    lookup (PyObject_GetAttr). This covers types with a user-defined
    __getattribute__ as well as class objects whose metaclass uses
    type.__getattribute__ (MRO search). The cache must be invalidated when
    __getattribute__ is added or removed.
    """

    def test_custom_getattribute_supplies_method(self):
        """A custom __getattribute__ that synthesizes the method is invoked on
        both the uncached and cached paths."""

        class Oracle:
            def __getattribute__(self, name):
                if name == "meaning_of_life":
                    return lambda: 42
                return object.__getattribute__(self, name)

        obj = Oracle()
        # Uncached, then cached (NULL sentinel + __getattribute__ dispatch).
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)
        for _ in range(100):
            self.assertEqual(get_meaning_of_life(obj), 42)

    def test_custom_getattribute_finds_real_method(self):
        """A real method is still reached when the custom __getattribute__
        delegates to object.__getattribute__, proving dispatch goes through the
        custom hook rather than the cache's own lookup."""

        seen = []

        class Oracle:
            def meaning_of_life(self):
                return 42

            def __getattribute__(self, name):
                seen.append(name)
                return object.__getattribute__(self, name)

        obj = Oracle()
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)
        for _ in range(100):
            self.assertEqual(get_meaning_of_life(obj), 42)
        # The custom __getattribute__ was invoked on every lookup, including
        # the cached ones.
        self.assertIn("meaning_of_life", seen)
        self.assertEqual(len(seen), 102)

    def test_getattribute_error_propagates(self):
        """If __getattribute__ raises for the method, the error propagates on
        both the uncached and cached paths."""

        class Oracle:
            def __getattribute__(self, name):
                raise AttributeError(name)

        obj = Oracle()
        with self.assertRaises(AttributeError):
            get_meaning_of_life(obj)
        # Cached NULL sentinel: __getattribute__ is still invoked and raises.
        with self.assertRaises(AttributeError):
            get_meaning_of_life(obj)

    def test_metaclass_instance_classmethod(self):
        """Calling a classmethod on a class object goes through the metaclass's
        type.__getattribute__ (MRO search), which the NULL sentinel handles via
        PyObject_GetAttr."""

        class Meta(type):
            pass

        class Oracle(metaclass=Meta):
            @classmethod
            def meaning_of_life(cls):
                return 42

        # Py_TYPE(Oracle) is Meta, whose tp_getattro is type_getattro.
        self.assertEqual(get_meaning_of_life(Oracle), 42)
        self.assertEqual(get_meaning_of_life(Oracle), 42)
        for _ in range(100):
            self.assertEqual(get_meaning_of_life(Oracle), 42)

    def test_metaclass_getattr_inherited_method(self):
        """When the metaclass defines __getattr__, an inherited classmethod
        must still be found via MRO (type.__getattribute__), NOT routed through
        the metaclass __getattr__ -- even after the NULL sentinel is cached."""

        class Meta(type):
            def __getattr__(cls, name):
                raise AttributeError(name)

        class Base(metaclass=Meta):
            @classmethod
            def meaning_of_life(cls):
                return 42

        class Child(Base):
            pass

        self.assertEqual(get_meaning_of_life(Child), 42)
        self.assertEqual(get_meaning_of_life(Child), 42)
        for _ in range(100):
            self.assertEqual(get_meaning_of_life(Child), 42)

    def test_metaclass_getattr_missing_method(self):
        """A method missing from the class MRO falls through to the metaclass
        __getattr__, on both the uncached and cached paths."""

        class Meta(type):
            def __getattr__(cls, name):
                if name == "meaning_of_life":
                    return lambda: 7
                raise AttributeError(name)

        class Oracle(metaclass=Meta):
            pass

        self.assertEqual(get_meaning_of_life(Oracle), 7)
        self.assertEqual(get_meaning_of_life(Oracle), 7)
        for _ in range(100):
            self.assertEqual(get_meaning_of_life(Oracle), 7)

    def test_add_getattribute_invalidates_method_cache(self):
        """Adding a custom __getattribute__ after a method was cached should
        invalidate the cache so dispatch goes through __getattribute__."""

        class Oracle:
            def meaning_of_life(self):
                return 42

        obj = Oracle()
        # Cache the real method via the generic lookup.
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)

        Oracle.__getattribute__ = lambda self, name: (lambda: 0)
        self.assertEqual(get_meaning_of_life(obj), 0)

    def test_remove_getattribute_invalidates_method_cache(self):
        """Removing a custom __getattribute__ after the NULL sentinel was
        cached should invalidate the cache so the real method is found."""

        class Oracle:
            def meaning_of_life(self):
                return 42

            def __getattribute__(self, name):
                if name == "meaning_of_life":
                    return lambda: 0
                return object.__getattribute__(self, name)

        obj = Oracle()
        # Cache the NULL sentinel + custom __getattribute__ dispatch.
        self.assertEqual(get_meaning_of_life(obj), 0)
        self.assertEqual(get_meaning_of_life(obj), 0)

        del Oracle.__getattribute__
        self.assertEqual(get_meaning_of_life(obj), 42)


class RaisingDescr:
    def __get__(self, obj, owner):
        raise ValueError("from __get__")


class RaisingGetAttributeMeta(type):
    def __getattribute__(cls, name):
        raise ValueError("from __getattribute__")


class RaisingPropertyMeta(type):
    @property
    def d(cls):
        raise ValueError("from metatype property")


class RaisingDescrMeta(type):
    d = RaisingDescr()


class LoadTypeMethodErrorTests(CinderXTestCase):
    """`C.d()` on a class the JIT knows (a global) loads the method through
    LoadTypeMethodCache. An error in that lookup must raise rather than leave
    the JIT calling a null callable.
    """

    def compile_call(self, cls):
        ns = {"C": cls}
        exec("def call(): return C.d()", ns)
        call = ns["call"]
        if cinderx.jit.is_enabled():
            self.assertTrue(cinderx.jit.force_compile(call))
            # Free-threaded builds don't use this cache.
            if not cinder_support.FREE_THREADING_BUILD:
                self.assertHIROpcodes(call, present=["FillTypeMethodCache"])
        return call

    def assert_call_raises(self, cls, message):
        call = self.compile_call(cls)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, message):
                call()

    def test_raising_descriptor(self):
        class C:
            d = RaisingDescr()

        self.assert_call_raises(C, "from __get__")

    def test_raising_metatype_getattribute(self):
        class C(metaclass=RaisingGetAttributeMeta):
            pass

        self.assert_call_raises(C, "from __getattribute__")

    def test_raising_metatype_data_descriptor(self):
        class C(metaclass=RaisingPropertyMeta):
            pass

        self.assert_call_raises(C, "from metatype property")

    def test_raising_metatype_descriptor(self):
        class C(metaclass=RaisingDescrMeta):
            pass

        self.assert_call_raises(C, "from __get__")

    def test_uninitialized_descriptor(self):
        for kind in (staticmethod, classmethod):
            with self.subTest(kind=kind.__name__):
                try:
                    descr = kind.__new__(kind)
                except TypeError:
                    self.skipTest(f"{kind.__name__}.__new__ requires a callable")

                class C:
                    d = descr

                call = self.compile_call(C)
                # 3.14 starts the callable as None instead of null.
                if sys.version_info >= (3, 14):
                    expected, message = TypeError, "not callable"
                else:
                    expected, message = RuntimeError, f"uninitialized {kind.__name__}"
                with self.assertRaisesRegex(expected, message):
                    call()


@dataclass(frozen=True)
class FrozenPoint:
    x: int
    y: int


class LoadMethodTypeReceiverTests(unittest.TestCase):
    """LoadMethodCache caches lookups on a receiver that is a class whose
    metaclass is `type`, keyed on that class and its version tag."""

    def test_function(self):
        class C:
            def method(self):
                return 42

        obj = C()
        for _ in range(3):
            self.assertEqual(call_on_class(C, obj), 42)

        C.method = lambda self: 0
        self.assertEqual(call_on_class(C, obj), 0)

        del C.method
        with self.assertRaises(AttributeError):
            call_on_class(C, obj)

    def test_base_modified(self):
        class Base:
            def method(self):
                return 42

        class Derived(Base):
            pass

        obj = Derived()
        for _ in range(3):
            self.assertEqual(call_on_class(Derived, obj), 42)

        Base.method = lambda self: 0
        self.assertEqual(call_on_class(Derived, obj), 0)

    def test_bases_reassigned(self):
        class Base1:
            def method(self):
                return 1

        class Base2:
            def method(self):
                return 2

        class Derived(Base1):
            pass

        obj = Derived()
        for _ in range(3):
            self.assertEqual(call_on_class(Derived, obj), 1)

        Derived.__bases__ = (Base2,)
        self.assertEqual(call_on_class(Derived, obj), 2)

    def test_alternating_receivers(self):
        class A:
            def method(self):
                return "a"

        class B:
            def method(self):
                return "b"

        for _ in range(3):
            self.assertEqual(call_on_class(A, None), "a")
            self.assertEqual(call_on_class(B, None), "b")

    def test_object_setattr(self):
        class Frozen:
            def __setattr__(self, name, value):
                raise AttributeError("frozen")

        obj = Frozen()
        for i in range(3):
            object_setattr(object, obj, i)
            self.assertEqual(obj.x, i)
        with self.assertRaises(AttributeError):
            obj.x = 100

    def test_object_setattr_rejected_for_builtin_override(self):
        # object.__setattr__ can't skip a C-level __setattr__ override; the
        # cached descriptor must still apply that check.
        for _ in range(3):
            with self.assertRaisesRegex(TypeError, "can't apply this __setattr__"):
                object_setattr(object, type("T", (), {}), 1)

    def test_frozen_dataclass(self):
        if cinderx.jit.is_enabled():
            self.assertTrue(cinderx.jit.force_compile(FrozenPoint.__init__))
        for i in range(3):
            p = FrozenPoint(i, y=i + 1)
            self.assertEqual((p.x, p.y), (i, i + 1))
        with self.assertRaises(FrozenInstanceError):
            p.x = 5

    def test_static_method(self):
        class C:
            @staticmethod
            def method(arg):
                return arg

        for _ in range(3):
            self.assertEqual(call_on_class(C, 42), 42)

    def test_class_method_binds_to_receiver(self):
        class Base:
            @classmethod
            def method(cls):
                return cls

        class Derived(Base):
            pass

        for _ in range(3):
            self.assertIs(call_on_class_no_args(Base), Base)
            self.assertIs(call_on_class_no_args(Derived), Derived)

    def test_builtin_class_method(self):
        class D(dict):
            pass

        for _ in range(3):
            self.assertIs(type(call_fromkeys(dict)), dict)
            self.assertIs(type(call_fromkeys(D)), D)
        self.assertEqual(call_fromkeys(D), {1: None, 2: None})

    def test_method_descriptor(self):
        class S(str):
            method = str.upper

        for _ in range(3):
            self.assertEqual(call_on_class(S, "a"), "A")

    def test_class_var_descriptor_added_later(self):
        class C:
            method = Caller(42)

        for _ in range(3):
            self.assertEqual(call_on_class_no_args(C), 42)

        # Caller is a heap type, so it could become a descriptor; the lookup
        # must not have been cached.
        Caller.__get__ = lambda self, obj, objtype: lambda: "descr"
        try:
            self.assertEqual(call_on_class_no_args(C), "descr")
        finally:
            del Caller.__get__
        self.assertEqual(call_on_class_no_args(C), 42)

    def test_metaclass_data_descriptor_wins(self):
        class C:
            def __name__(self):
                return "method"

        for _ in range(3):
            with self.assertRaisesRegex(TypeError, "'str' object is not callable"):
                call_name_on_class(C, C())

    def test_metaclass_method(self):
        class C:
            pass

        for _ in range(3):
            self.assertEqual(call_mro_on_class(C), [C, object])
            self.assertEqual(call_mro_on_class(int), [int, object])

    def test_custom_metaclass(self):
        class Meta(type):
            def method(cls, obj):
                return "meta"

        class C(metaclass=Meta):
            def method(self):
                return "class"

        for _ in range(3):
            self.assertEqual(call_on_class(C, C()), "class")
        del C.method
        self.assertEqual(call_on_class(C, C()), "meta")

    def test_static_method_reinitialized(self):
        class C:
            @staticmethod
            @cinderx.jit.jit_suppress
            def method():
                return 1

        descriptor = C.__dict__["method"]
        old_callable = weakref.ref(descriptor.__func__)
        receivers = (C, C())
        for _ in range(3):
            for receiver in receivers:
                self.assertEqual(call_on_class_no_args(receiver), 1)
        descriptor.__init__(lambda: 2)
        gc.collect()
        self.assertIsNone(old_callable())
        for receiver in receivers:
            self.assertEqual(call_on_class_no_args(receiver), 2)

    def test_class_method_reinitialized(self):
        class Base:
            @classmethod
            @cinderx.jit.jit_suppress
            def method(cls):
                return cls

        class Derived(Base):
            pass

        descriptor = Base.__dict__["method"]
        old_callable = weakref.ref(descriptor.__func__)
        receivers = (Base(), Base, Derived)
        for _ in range(3):
            for receiver in receivers:
                expected = receiver if isinstance(receiver, type) else Base
                self.assertIs(call_on_class_no_args(receiver), expected)
        descriptor.__init__(lambda cls: (cls, 42))
        gc.collect()
        self.assertIsNone(old_callable())
        for receiver in receivers:
            expected = receiver if isinstance(receiver, type) else Base
            self.assertEqual(call_on_class_no_args(receiver), (expected, 42))

    def test_class_method_reinitialized_with_descriptor(self):
        class Callable:
            def __call__(self, cls):
                return ("call", cls)

            def __get__(self, obj, objtype):
                return lambda: ("get", obj, objtype)

        class C:
            @classmethod
            def method(cls):
                return cls

        obj = C()
        for _ in range(3):
            self.assertIs(call_on_class_no_args(C), C)
            self.assertIs(call_on_class_no_args(obj), C)
        descriptor = C.__dict__["method"]
        descriptor.__init__(Callable())
        for receiver in (C, obj):
            # The oracle must not use another JIT method-load site.
            expected = getattr(receiver, "method")()  # noqa: B009
            self.assertEqual(call_on_class_no_args(receiver), expected)
        descriptor.__init__(lambda cls: (cls, 42))
        self.assertEqual(call_on_class_no_args(C), (C, 42))
        self.assertEqual(call_on_class_no_args(obj), (C, 42))

    def test_descriptor_reinitialized_with_noncallable(self):
        for wrapper in (staticmethod, classmethod):
            with self.subTest(wrapper=wrapper):
                descriptor = wrapper(lambda *args: 1)
                cls = type("C", (), {"method": descriptor})
                obj = cls()
                for _ in range(3):
                    self.assertEqual(call_on_class_no_args(cls), 1)
                    self.assertEqual(call_on_class_no_args(obj), 1)
                descriptor.__init__(None)
                for receiver in (cls, obj):
                    with self.assertRaises(TypeError):
                        call_on_class_no_args(receiver)
                descriptor.__init__(lambda *args: 2)
                self.assertEqual(call_on_class_no_args(cls), 2)
                self.assertEqual(call_on_class_no_args(obj), 2)

    def test_descriptor_new_without_callable(self):
        for wrapper in (staticmethod, classmethod):
            with self.subTest(wrapper=wrapper):
                if sys.version_info >= (3, 15):
                    # __new__ initializes the wrapped value on these versions.
                    with self.assertRaises(TypeError):
                        wrapper.__new__(wrapper)
                    descriptor = wrapper.__new__(wrapper, None)
                else:
                    descriptor = wrapper.__new__(wrapper)
                cls = type("C", (), {"method": descriptor})
                for receiver in (cls, cls()):
                    try:
                        # The oracle must not use another JIT method-load site.
                        getattr(receiver, "method")()  # noqa: B009
                    except (RuntimeError, TypeError) as error:
                        error_type = type(error)
                    else:
                        self.fail("descriptor without a callable unexpectedly callable")
                    with self.assertRaises(error_type):
                        call_on_class_no_args(receiver)

    def test_mixed_instance_and_class_receivers(self):
        class C:
            @staticmethod
            def method(arg):
                return arg

        obj = C()
        for _ in range(10):
            self.assertEqual(call_on_class(obj, 1), 1)
            self.assertEqual(call_on_class(C, 2), 2)
        C.method = staticmethod(lambda arg: arg + 10)
        self.assertEqual(call_on_class(obj, 1), 11)
        self.assertEqual(call_on_class(C, 2), 12)

    def test_mixed_classmethod_binding(self):
        class Base:
            @classmethod
            def method(cls):
                return cls

        class Derived(Base):
            pass

        obj = Base()
        for _ in range(10):
            self.assertIs(call_on_class_no_args(obj), Base)
            self.assertIs(call_on_class_no_args(Derived), Derived)

    def test_more_than_four_class_receivers(self):
        classes = [
            type(f"C{i}", (), {"method": staticmethod(lambda arg, i=i: i)})
            for i in range(6)
        ]
        for _ in range(10):
            for i, cls in enumerate(classes):
                self.assertEqual(call_on_class(cls, None), i)
        classes[2].method = staticmethod(lambda arg: 42)
        self.assertEqual(call_on_class(classes[2], None), 42)
        for i in (0, 1, 3, 4, 5):
            self.assertEqual(call_on_class(classes[i], None), i)

    def test_full_instance_cache_then_class_receiver(self):
        classes = [
            type(f"C{i}", (), {"method": staticmethod(lambda arg, i=i: i)})
            for i in range(4)
        ]
        objects = [cls() for cls in classes]
        for _ in range(10):
            for i, obj in enumerate(objects):
                self.assertEqual(call_on_class(obj, None), i)
            self.assertEqual(call_on_class(classes[0], None), 0)
        classes[0].method = staticmethod(lambda arg: 42)
        self.assertEqual(call_on_class(objects[0], None), 42)
        self.assertEqual(call_on_class(classes[0], None), 42)

    def test_receiver_collection_and_replacement(self):
        for i in range(20):
            cls = type("Temporary", (), {"method": staticmethod(lambda arg, i=i: i)})
            self.assertEqual(call_on_class(cls, None), i)
            del cls
            gc.collect()

    def test_polymorphic_classmethod_invalidation(self):
        class Base:
            @classmethod
            def method(cls):
                return cls

        classes = [type(f"C{i}", (Base,), {}) for i in range(4)]
        for _ in range(10):
            for cls in classes:
                self.assertIs(call_on_class_no_args(cls), cls)
        Base.method = classmethod(lambda cls: (cls, 42))
        for cls in classes:
            self.assertEqual(call_on_class_no_args(cls), (cls, 42))


class LoadModuleMethodCacheTests(CinderXTestCase):
    @skip_if_ft("T250369692: LoadModuleAttrCached not supported with free-threading")
    def test_load_method_from_module(self):
        with cinder_support.temp_sys_path() as tmp:
            (tmp / "tmp_a.py").write_text(
                dedent(
                    """
                    a = 1
                    def get_a():
                        return 1+2
                    """
                ),
                encoding="utf8",
            )
            (tmp / "tmp_b.py").write_text(
                dedent(
                    """
                    import tmp_a

                    def test():
                        return tmp_a.get_a()
                    """
                ),
                encoding="utf8",
            )

            import tmp_b

            self.assertHIROpcodes(tmp_b.test, present=["LoadModuleAttrCached"])

            self.assertEqual(tmp_b.test(), 3)
            self.assertTrue(cinderx.jit.is_jit_compiled(tmp_b.test))

            import tmp_a

            tmp_a.get_a = lambda: 10
            self.assertEqual(tmp_b.test(), 10)
            delattr(tmp_a, "get_a")
            with self.assertRaises(AttributeError):
                tmp_b.test()

    @skip_if_ft("T250369692: LoadModuleAttrCached not supported with free-threading")
    def test_load_method_from_strict_module(self):
        strict_sandbox = base_sandbox.use_cm(sandbox, self)
        code_str = """
        import __strict__
        a = 1
        def get_a():
            return 1+2
        """
        strict_sandbox.write_file("tmp_a.py", code_str)
        code_str = """
        import __strict__
        import tmp_a

        def test():
            return tmp_a.get_a()
        """
        strict_sandbox.write_file("tmp_b.py", code_str)
        tmp_b = strict_sandbox.strict_import("tmp_b")
        self.assertHIROpcodes(tmp_b.test, present=["LoadModuleAttrCached"])
        # prime the cache
        self.assertEqual(tmp_b.test(), 3)
        self.assertEqual(tmp_b.test(), 3)


LEAF_SOURCE = """
    class Klass:
        pass

    def python_func(value):
        return value + 1

    c_func = len

    class Callable:
        def __call__(self, value):
            return value + 3

    class NonCallable:
        pass

    callable_obj = Callable()
    attr = Klass
    """


@cinder_support.failUnlessJITCompiled
def get_module_name(module):
    return module.__name__


class ModuleReceiverReuseTests(unittest.TestCase):
    """Module attribute caches don't keep the module alive.  A module can be
    freed while its dict lives on, as the globals of its functions do when it
    replaces itself in sys.modules (torch._VF), and the next module allocated
    at its address must not be served the old dict's attributes.
    """

    def test_new_module_at_freed_module_address(self):
        dicts = []
        for i in range(200):
            module = types.ModuleType(f"module_{i}")
            self.assertEqual(get_module_name(module), f"module_{i}")
            dicts.append(module.__dict__)
            del module

    @skip_if_ft("T250369692: LoadModuleAttrCached not supported with free-threading")
    def test_new_module_at_freed_module_address_profiled(self):
        # With a profile the receiver is known to be a module, so the read goes
        # through LoadModuleAttrCached rather than the attribute cache.
        source = """
            import types
            import cinderx.jit

            def get_name(module):
                return module.__name__

            dicts = []
            for i in range(200):
                module = types.ModuleType(f"module_{i}")
                name = get_name(module)
                assert name == f"module_{i}", name
                dicts.append(module.__dict__)
                del module
            print(cinderx.jit.get_function_hir_opcode_counts(get_name))
        """
        result = subprocess.run(
            [sys.executable, "-c", dedent(source)],
            capture_output=True,
            encoding=cinder_support.ENCODING,
            env={
                **cinder_support.subprocess_env(),
                "CINDERX_JIT_COMPILE_N_CALLS": "2",
                "CINDERX_JIT_BACKGROUND_COMPILE": "0",
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("LoadModuleAttrCached", result.stdout)


@skip_if_ft("T250369692: LoadModuleAttrCached not supported with free-threading")
# pyrefly: ignore [bad-argument-type]
@skip_if_prefork("the compiled function shows up as a leak due to immortalization")
class ModuleAttrPinTests(unittest.TestCase):
    """The JIT resolves a module attribute at compile time and pins it with a
    GuardIs when the value is a module or a stable callable. Rebinding such an
    attribute has to deopt and re-execute the LOAD_ATTR in the interpreter,
    which only works if the deopt's FrameState still holds the module receiver
    on the operand stack. Before T284563326 was fixed the receiver was missing,
    so the interpreter read the stack slot underneath it: a segfault with
    nothing below, a wrong receiver otherwise.
    """

    def _import(self, tmp, name, source):
        (tmp / f"{name}.py").write_text(dedent(source), encoding="utf8")
        # The directory finder caches tmp's listing on the first import, so a
        # file written afterwards can be missed (stale cache), surfacing as a
        # flaky ModuleNotFoundError on Windows.
        importlib.invalidate_caches()
        return importlib.import_module(name)

    def _assert_attr_pinned(self, func, num_pins=1):
        """Without the pin there's no GuardIs on the attribute, and the deopt
        path these tests are about never runs."""
        self.assertTrue(cinderx.jit.is_jit_compiled(func))
        counts = cinderx.jit.get_function_hir_opcode_counts(func)
        self.assertIsNotNone(counts)
        self.assertIn("LoadModuleAttrCached", counts)
        # One GuardIs pins the module global, the rest pin attribute values.
        self.assertGreaterEqual(counts.get("GuardIs", 0), num_pins + 1)

    def _assert_attr_not_pinned(self, func):
        self.assertTrue(cinderx.jit.is_jit_compiled(func))
        counts = cinderx.jit.get_function_hir_opcode_counts(func)
        self.assertIsNotNone(counts)
        self.assertIn("LoadModuleAttrCached", counts)
        self.assertEqual(counts.get("GuardIs", 0), 1)

    def _guard_deopts(self, qualname):
        deopts = cinderx.jit.get_and_clear_runtime_stats().get("deopt") or []
        return sum(
            event["int"]["count"]
            for event in deopts
            if event["normal"]["func_qualname"] == qualname
            and event["normal"]["reason"] == "GuardFailure"
        )

    def test_rebind_class_valued_attr(self):
        with cinder_support.temp_sys_path() as tmp:
            leaf = self._import(tmp, "pin_leaf", LEAF_SOURCE)
            user = self._import(
                tmp,
                "pin_user",
                """
                import pin_leaf

                def load():
                    return pin_leaf.attr
                """,
            )
            cinderx.jit.force_compile(user.load)
            self._assert_attr_pinned(user.load)
            self.assertIs(user.load(), leaf.Klass)

            cinderx.jit.get_and_clear_runtime_stats()
            leaf.attr = 2
            self.assertEqual(user.load(), 2)
            self.assertGreaterEqual(self._guard_deopts("load"), 1)

    def test_rebind_python_function_valued_attr(self):
        with cinder_support.temp_sys_path() as tmp:
            leaf = self._import(tmp, "pin_leaf", LEAF_SOURCE)
            user = self._import(
                tmp,
                "pin_user",
                """
                import pin_leaf

                def call(value):
                    return pin_leaf.python_func(value)
                """,
            )
            cinderx.jit.force_compile(user.call)
            self._assert_attr_pinned(user.call)
            self.assertEqual(user.call(40), 41)

            cinderx.jit.get_and_clear_runtime_stats()
            leaf.python_func = lambda value: value + 2
            self.assertEqual(user.call(40), 42)
            self.assertGreaterEqual(self._guard_deopts("call"), 1)

    def test_rebind_c_function_valued_attr(self):
        with cinder_support.temp_sys_path() as tmp:
            leaf = self._import(tmp, "pin_leaf", LEAF_SOURCE)
            user = self._import(
                tmp,
                "pin_user",
                """
                import pin_leaf

                def call(value):
                    return pin_leaf.c_func(value)
                """,
            )
            cinderx.jit.force_compile(user.call)
            self._assert_attr_pinned(user.call)
            self.assertEqual(user.call([1, 2]), 2)

            cinderx.jit.get_and_clear_runtime_stats()
            leaf.c_func = lambda value: len(value) + 1
            self.assertEqual(user.call([1, 2]), 3)
            self.assertGreaterEqual(self._guard_deopts("call"), 1)

    def test_pinned_c_function_does_not_reenter_jit_shutdown(self):
        source = dedent("""
            import _cinderx
            import cinderx.jit

            def call():
                return _cinderx.is_sanitizer_build()

            cinderx.jit.force_compile(call)
            call()
        """)
        subprocess.run(
            [sys.executable, "-X", "jit-all", "-c", source],
            check=True,
            env=cinder_support.subprocess_env(),
        )

    def test_callable_instance_valued_attr_is_not_pinned(self):
        with cinder_support.temp_sys_path() as tmp:
            leaf = self._import(tmp, "pin_leaf", LEAF_SOURCE)
            user = self._import(
                tmp,
                "pin_user",
                """
                import pin_leaf

                def call(value):
                    return pin_leaf.callable_obj(value)
                """,
            )
            cinderx.jit.force_compile(user.call)
            self._assert_attr_not_pinned(user.call)
            self.assertEqual(user.call(40), 43)

            leaf.callable_obj.__class__ = leaf.NonCallable
            with self.assertRaisesRegex(TypeError, "object is not callable"):
                user.call(40)

    def test_rebind_class_valued_attr_with_stack_underneath(self):
        """The receiver isn't at the bottom of the operand stack here, so a
        deopt that drops it loads the attribute off the wrong object rather
        than crashing."""
        with cinder_support.temp_sys_path() as tmp:
            leaf = self._import(tmp, "pin_leaf", LEAF_SOURCE)
            user = self._import(
                tmp,
                "pin_user",
                """
                import pin_leaf

                def load(other):
                    return [other, pin_leaf.attr]
                """,
            )
            cinderx.jit.force_compile(user.load)
            self._assert_attr_pinned(user.load)
            self.assertEqual(user.load("sentinel"), ["sentinel", leaf.Klass])

            cinderx.jit.get_and_clear_runtime_stats()
            leaf.attr = 2
            self.assertEqual(user.load("sentinel"), ["sentinel", 2])
            self.assertGreaterEqual(self._guard_deopts("load"), 1)

    def test_rebind_module_valued_attr(self):
        with cinder_support.temp_sys_path() as tmp:
            self._import(tmp, "pin_leaf", LEAF_SOURCE)
            mid = self._import(tmp, "pin_mid", "import pin_leaf")
            user = self._import(
                tmp,
                "pin_user",
                """
                import pin_mid

                def load():
                    return pin_mid.pin_leaf
                """,
            )
            cinderx.jit.force_compile(user.load)
            self._assert_attr_pinned(user.load)
            self.assertIs(user.load(), sys.modules["pin_leaf"])

            cinderx.jit.get_and_clear_runtime_stats()
            mid.pin_leaf = "rebound"
            self.assertEqual(user.load(), "rebound")
            self.assertGreaterEqual(self._guard_deopts("load"), 1)

    def test_rebind_leaf_of_module_chain(self):
        with cinder_support.temp_sys_path() as tmp:
            leaf = self._import(tmp, "pin_leaf", LEAF_SOURCE)
            self._import(tmp, "pin_mid", "import pin_leaf")
            user = self._import(
                tmp,
                "pin_user",
                """
                import pin_mid

                def load():
                    return pin_mid.pin_leaf.Klass
                """,
            )
            cinderx.jit.force_compile(user.load)
            # Both levels of the chain are pinned: the submodule and the class.
            self._assert_attr_pinned(user.load, num_pins=2)
            self.assertIs(user.load(), leaf.Klass)

            cinderx.jit.get_and_clear_runtime_stats()
            leaf.Klass = "rebound"
            self.assertEqual(user.load(), "rebound")
            self.assertGreaterEqual(self._guard_deopts("load"), 1)

    def test_rebind_intermediate_module_of_chain(self):
        with cinder_support.temp_sys_path() as tmp:
            leaf = self._import(tmp, "pin_leaf", LEAF_SOURCE)
            mid = self._import(tmp, "pin_mid", "import pin_leaf")
            other = self._import(tmp, "pin_other", "Klass = 'other-klass'")
            user = self._import(
                tmp,
                "pin_user",
                """
                import pin_mid

                def load():
                    return pin_mid.pin_leaf.Klass
                """,
            )
            cinderx.jit.force_compile(user.load)
            self._assert_attr_pinned(user.load, num_pins=2)
            self.assertIs(user.load(), leaf.Klass)

            # Deopts on the first of the two loads, so the interpreter has to
            # re-execute both of them.
            cinderx.jit.get_and_clear_runtime_stats()
            mid.pin_leaf = other
            self.assertEqual(user.load(), "other-klass")
            self.assertGreaterEqual(self._guard_deopts("load"), 1)

    def test_mock_patch_class_valued_attr(self):
        """`mock.patch` of a class-valued module attribute, the idiom that
        made test_webbrowser crash."""
        with cinder_support.temp_sys_path() as tmp:
            leaf = self._import(tmp, "pin_leaf", LEAF_SOURCE)
            user = self._import(
                tmp,
                "pin_user",
                """
                import pin_leaf

                def load():
                    return pin_leaf.attr
                """,
            )
            cinderx.jit.force_compile(user.load)
            self._assert_attr_pinned(user.load)
            self.assertIs(user.load(), leaf.Klass)

            with patch.object(leaf, "attr") as mock_attr:
                self.assertIs(user.load(), mock_attr)
            self.assertIs(user.load(), leaf.Klass)

    def test_delete_class_valued_attr(self):
        with cinder_support.temp_sys_path() as tmp:
            leaf = self._import(tmp, "pin_leaf", LEAF_SOURCE)
            user = self._import(
                tmp,
                "pin_user",
                """
                import pin_leaf

                def load():
                    return pin_leaf.attr
                """,
            )
            cinderx.jit.force_compile(user.load)
            self._assert_attr_pinned(user.load)
            self.assertIs(user.load(), leaf.Klass)

            del leaf.attr
            with self.assertRaises(AttributeError):
                user.load()


@cinder_support.failUnlessJITCompiled
@failUnlessHasOpcodes("LOAD_ATTR")
def get_foo(obj):
    return obj.foo


class LoadAttrCacheTests(unittest.TestCase):
    def test_dict_reassigned(self):
        class Base:  # noqa: B903
            def __init__(self, x):
                self.foo = x

        obj1 = Base(100)
        obj2 = Base(200)
        # uncached
        self.assertEqual(get_foo(obj1), 100)
        # cached
        self.assertEqual(get_foo(obj1), 100)
        self.assertEqual(get_foo(obj2), 200)
        obj1.__dict__ = {"foo": 200}
        self.assertEqual(get_foo(obj1), 200)
        self.assertEqual(get_foo(obj2), 200)

    def test_dict_mutated(self):
        class Base:  # noqa: B903
            def __init__(self, foo):
                self.foo = foo

        obj = Base(100)
        # uncached
        self.assertEqual(get_foo(obj), 100)
        # cached
        self.assertEqual(get_foo(obj), 100)
        obj.__dict__["foo"] = 200
        self.assertEqual(get_foo(obj), 200)

    def test_dict_resplit(self):
        # This causes one resize of the instance dictionary, which should cause
        # it to go from split -> combined -> split.
        class Base:
            def __init__(self):
                self.foo, self.a, self.b = 100, 200, 300
                self.c, self.d, self.e = 400, 500, 600

        obj = Base()
        # uncached
        self.assertEqual(get_foo(obj), 100)
        # cached
        self.assertEqual(get_foo(obj), 100)
        obj.foo = 800
        self.assertEqual(get_foo(obj), 800)

    def test_dict_combined(self):
        class Base:  # noqa: B903
            def __init__(self, foo):
                self.foo = foo

        obj1 = Base(100)
        # uncached
        self.assertEqual(get_foo(obj1), 100)
        # cached
        self.assertEqual(get_foo(obj1), 100)
        obj2 = Base(200)
        obj2.bar = 300
        # At this point the dictionary should still be split
        obj3 = Base(400)
        obj3.baz = 500
        # Assigning 'baz' should clear the cached key object for Base and leave
        # existing instance dicts in the following states:
        #
        # obj1.__dict__ - Split
        # obj2.__dict__ - Split
        # obj3.__dict__ - Combined
        obj4 = Base(600)
        self.assertEqual(get_foo(obj1), 100)
        self.assertEqual(get_foo(obj2), 200)
        self.assertEqual(get_foo(obj3), 400)
        self.assertEqual(get_foo(obj4), 600)

    @passUnless(
        sys.version_info >= (3, 15),
        "_Py_AFTER_ITEMS slots are supported starting in Python 3.15",
    )
    def test_tuple_subclass_slot_after_items(self):
        class SlotTuple(tuple):
            __slots__ = ("foo",)

        @cinder_support.failUnlessJITCompiled
        @failUnlessHasOpcodes("LOAD_ATTR")
        def get_attr(o):
            return o.foo

        obj = SlotTuple(("tuple item",))
        obj.foo = "slot value"

        # Uncached
        self.assertEqual(get_attr(obj), "slot value")
        # Cached
        self.assertEqual(get_attr(obj), "slot value")

    def test_descr_type_mutated(self):
        class Descr:
            def __get__(self, obj, ty):
                return "I'm a getter!"

            def __set__(self, obj, ty):
                raise RuntimeError("unimplemented")

        class C:
            foo = Descr()

        @cinder_support.failUnlessJITCompiled
        def get_attr(o):
            return o.foo

        c = C()
        self.assertEqual(get_attr(c), "I'm a getter!")
        c.__dict__["foo"] = "I'm an attribute!"
        self.assertEqual(get_attr(c), "I'm a getter!")
        descr_set = Descr.__set__
        del Descr.__set__
        self.assertEqual(get_attr(c), "I'm an attribute!")
        Descr.__set__ = descr_set
        self.assertEqual(get_attr(c), "I'm a getter!")

    def test_descr_type_changed(self):
        class Descr:
            def __get__(self, obj, ty):
                return "get"

            def __set__(self, obj, ty):
                raise RuntimeError("unimplemented")

        class GetDescr:
            def __get__(self, obj, ty):
                return "only get"

        class C:
            foo = Descr()

        @cinder_support.failUnlessJITCompiled
        def get_attr(o):
            return o.foo

        c = C()
        self.assertEqual(get_attr(c), "get")
        c.__dict__["foo"] = "attribute"
        self.assertEqual(get_attr(c), "get")
        C.__dict__["foo"].__class__ = GetDescr
        self.assertEqual(get_attr(c), "attribute")
        del c.__dict__["foo"]
        self.assertEqual(get_attr(c), "only get")
        C.__dict__["foo"].__class__ = Descr
        self.assertEqual(get_attr(c), "get")

    def test_shared_descr_type_across_cache_entries(self):
        """Two types share the same descriptor type in the same cache.

        When one type changes and its cache entry is reset, the descriptor
        type watch must survive for the remaining entry. Otherwise mutating
        the descriptor type (e.g. removing __set__) won't invalidate the
        surviving entry.
        """

        class Descr:
            def __get__(self, obj, ty):
                return "descr"

            def __set__(self, obj, val):
                raise RuntimeError("unimplemented")

        class T1:
            foo = Descr()

        class T2:
            foo = Descr()

        @cinder_support.failUnlessJITCompiled
        def get_attr(o):
            return o.foo

        t1 = T1()
        t2 = T2()

        # Prime and cache both entries (same descriptor type Descr).
        self.assertEqual(get_attr(t1), "descr")
        self.assertEqual(get_attr(t1), "descr")
        self.assertEqual(get_attr(t2), "descr")
        self.assertEqual(get_attr(t2), "descr")

        # Both t1 and t2 have instance dict entries shadowed by
        # the data descriptor.
        t1.__dict__["foo"] = "t1 attr"
        t2.__dict__["foo"] = "t2 attr"
        self.assertEqual(get_attr(t1), "descr")
        self.assertEqual(get_attr(t2), "descr")

        # Invalidate T1's cache entry by mutating T1. This must NOT
        # unwatch Descr from the descriptor watcher since T2's entry
        # still depends on it.
        T1.bar = 1

        # Now mutate the descriptor type: removing __set__ makes Descr
        # no longer a data descriptor. T2's entry must be invalidated
        # so the instance attribute is returned instead.
        del Descr.__set__
        self.assertEqual(get_attr(t2), "t2 attr")

    def test_non_data_descr_becomes_data_descr(self):
        """When __set__ is added to a non-data descriptor type, it becomes a
        data descriptor and should take priority over instance dict entries."""

        class NonDataDescr:
            def __get__(self, obj, ty):
                return "from_descr"

        class C:
            foo = NonDataDescr()

        @cinder_support.failUnlessJITCompiled
        def get_attr(o):
            return o.foo

        c = C()
        # Non-data descriptor: instance dict takes priority
        c.__dict__["foo"] = "from_dict"
        self.assertEqual(get_attr(c), "from_dict")
        self.assertEqual(get_attr(c), "from_dict")

        # Add __set__ to make it a data descriptor: descriptor now takes
        # priority over instance dict
        NonDataDescr.__set__ = lambda self, obj, val: None
        self.assertEqual(get_attr(c), "from_descr")
        self.assertEqual(get_attr(c), "from_descr")

        # Remove __set__ again: back to non-data descriptor
        del NonDataDescr.__set__
        self.assertEqual(get_attr(c), "from_dict")

    @passIf(
        cinderx.jit.is_enabled(),
        "T214641462: Not clear why this is failing, but it is",
    )
    def test_type_destroyed(self):
        class A:
            pass

        class Attr:
            foo = "in Attr"

        # When C is first created with A as a base, return a normal MRO. When
        # __bases__ is reassigned later to use Attr as a base, return an MRO
        # without C in it. This gives us a type with no reference cycles in it,
        # which can be destroyed without running the GC (which calls
        # type_clear() and hides the bug).
        class NoSelfMRO(type):
            def mro(cls):
                if cls.__bases__ == (A,):
                    return (cls, A, object)
                return (cls.__bases__[0], object)

        class C(A, metaclass=NoSelfMRO):
            __slots__ = ()

        C.__bases__ = (Attr,)

        @cinder_support.failUnlessJITCompiled
        def get_attr(o):
            return o.foo

        c = C()
        self.assertEqual(get_attr(c), "in Attr")

        del c
        del C

        class D:
            foo = "in D"

        d = D()
        self.assertEqual(get_attr(d), "in D")

    def test_property_raises_attr_error_with_getattr_fallback(self):
        """When a property raises AttributeError on a type with __getattr__,
        __getattr__ should be invoked as a fallback, matching CPython's
        _Py_slot_tp_getattr_hook behavior."""

        class C:
            @property
            def foo(self):
                raise AttributeError("nope")

            def __getattr__(self, name):
                return f"fallback:{name}"

        @cinder_support.failUnlessJITCompiled
        def get_attr(o):
            return o.foo

        c = C()
        # Uncached
        self.assertEqual(get_attr(c), "fallback:foo")
        # Cached
        self.assertEqual(get_attr(c), "fallback:foo")

    def test_data_descriptor_raises_attr_error_with_getattr_fallback(self):
        """When a data descriptor's __get__ raises AttributeError on a type
        with __getattr__, __getattr__ should be invoked as a fallback."""

        class RaisingDescr:
            def __get__(self, obj, cls):
                raise AttributeError("custom descr error")

            def __set__(self, obj, val):
                pass

        class C:
            x = RaisingDescr()

            def __getattr__(self, name):
                return f"fallback:{name}"

        @cinder_support.failUnlessJITCompiled
        def get_attr(o):
            return o.x

        c = C()
        # Uncached
        self.assertEqual(get_attr(c), "fallback:x")
        # Cached
        self.assertEqual(get_attr(c), "fallback:x")

    def test_non_data_descriptor_raises_attr_error_with_getattr_fallback(self):
        """When a non-data descriptor's __get__ raises AttributeError on a type
        with __getattr__, __getattr__ should be invoked as a fallback."""

        class RaisingDescr:
            def __get__(self, obj, cls):
                raise AttributeError("non-data descr error")

        class C:
            x = RaisingDescr()

            def __getattr__(self, name):
                return f"fallback:{name}"

        @cinder_support.failUnlessJITCompiled
        def get_attr(o):
            return o.x

        c = C()
        # Uncached
        self.assertEqual(get_attr(c), "fallback:x")
        # Cached
        self.assertEqual(get_attr(c), "fallback:x")

    def test_property_no_error_with_getattr(self):
        """When a property succeeds on a type with __getattr__, the property
        value should be returned normally (not __getattr__)."""

        class C:
            @property
            def foo(self):
                return "from_property"

            def __getattr__(self, name):
                return f"fallback:{name}"

        @cinder_support.failUnlessJITCompiled
        def get_attr(o):
            return o.foo

        c = C()
        # Uncached
        self.assertEqual(get_attr(c), "from_property")
        # Cached
        self.assertEqual(get_attr(c), "from_property")

    def test_instance_dict_miss_with_getattr_fallback(self):
        """When an attribute is not in the instance dict on a type with
        __getattr__, __getattr__ should be invoked."""

        class C:
            def __init__(self):
                self.existing = 42

            def __getattr__(self, name):
                return f"fallback:{name}"

        @cinder_support.failUnlessJITCompiled
        def get_existing(o):
            return o.existing

        @cinder_support.failUnlessJITCompiled
        def get_missing(o):
            return o.missing

        c = C()
        # Instance dict hit should work normally
        self.assertEqual(get_existing(c), 42)
        self.assertEqual(get_existing(c), 42)
        # Instance dict miss should fall through to __getattr__
        self.assertEqual(get_missing(c), "fallback:missing")
        self.assertEqual(get_missing(c), "fallback:missing")


class TypeAttrFillReentrancyTests(unittest.TestCase):
    """The MRO lookup that fills a class attribute entry can run arbitrary code.

    Looking up `mykey` in a class dict that also holds a non-str key with the
    same hash calls that key's __eq__, which here modifies the class being read
    (as test_descr's test_type_lookup_mro_reference does).
    """

    def make_class(self, on_eq):
        class Base:
            mykey = "from Base"

        class Base2:
            mykey = "from Base2"

        class MyKey:
            def __hash__(self):
                return hash("mykey")

            def __eq__(self, other):
                X.__bases__ = (Base2,)
                on_eq()
                return False

        with warnings.catch_warnings():
            # 3.14+ warns about the non-str key.
            warnings.simplefilter("ignore", RuntimeWarning)
            X = type("X", (Base,), {MyKey(): 5})
        return X

    def test_class_modified_during_fill(self):
        @cinder_support.failUnlessJITCompiled
        def read(cls):
            return cls.mykey

        class Y:
            mykey = "from Y"

        # Puts the cache on class receivers before X's first lookup, so that
        # lookup happens while filling X's entry.
        self.assertEqual(read(Y), "from Y")
        X = self.make_class(lambda: None)
        self.assertEqual(read(X), "from Base")
        self.assertEqual(read(Y), "from Y")

    def test_cache_reentered_during_fill(self):
        @cinder_support.failUnlessJITCompiled
        def read(cls):
            return cls.mykey

        class Y:
            mykey = "from Y"

        class Z:
            mykey = "from Z"

        self.assertEqual(read(Y), "from Y")
        # Modifying X frees its entry, which the nested read of Z then claims.
        # X's value must not be written into Z's entry.
        X = self.make_class(lambda: read(Z))
        self.assertEqual(read(X), "from Base")
        self.assertEqual(read(Z), "from Z")
        self.assertEqual(read(Y), "from Y")


def has_materialized_dict(obj) -> bool:
    # The GC visits a materialized __dict__, or the inline values if there's none.
    return any(type(r) is dict for r in gc.get_referents(obj))


@cinder_support.failUnlessJITCompiled
@failUnlessHasOpcodes("LOAD_ATTR")
def get_flag(obj):
    return obj.flag


@passIf(sys.version_info >= (3, 14), "Tests 3.12's inline values")
class InlineValuesTests(unittest.TestCase):
    """JIT attribute lookups read inline values without materializing __dict__."""

    def test_load_method(self):
        class Oracle:
            def __init__(self):
                self.value = 1

            def meaning_of_life(self):
                return 42

        obj = Oracle()
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertEqual(get_meaning_of_life(obj), 42)
        self.assertFalse(has_materialized_dict(obj))

    def test_load_method_shadowed_by_instance(self):
        class Oracle:
            def __init__(self):
                self.value = 1

            def meaning_of_life(self):
                return 42

        self.assertEqual(get_meaning_of_life(Oracle()), 42)
        obj = Oracle()
        obj.meaning_of_life = nothing
        self.assertEqual(get_meaning_of_life(obj), 0)
        self.assertFalse(has_materialized_dict(obj))

    def test_load_attr_class_var_shadowed_by_instance(self):
        class Flagged:
            flag = "class"

            def __init__(self, shadow):
                self.value = 1
                if shadow:
                    self.flag = "instance"

        shadowed = Flagged(True)
        plain = Flagged(False)
        for _ in range(3):
            self.assertEqual(get_flag(shadowed), "instance")
            self.assertEqual(get_flag(plain), "class")
        self.assertFalse(has_materialized_dict(shadowed))
        self.assertFalse(has_materialized_dict(plain))

    def test_store_attr_class_var(self):
        class Defaults:
            foo = 0

            def __init__(self):
                self.value = 1
                self.foo = 1

        objs = [Defaults() for _ in range(3)]
        for i, obj in enumerate(objs):
            set_foo(obj, i + 10)
        for i, obj in enumerate(objs):
            self.assertEqual(obj.foo, i + 10)
            self.assertFalse(has_materialized_dict(obj))
        self.assertEqual(Defaults.foo, 0)


@cinder_support.failUnlessJITCompiled
@failUnlessHasOpcodes("STORE_ATTR")
def set_foo(x, val):
    x.foo = val


class DataDescr:
    def __init__(self, val):
        self.val = val
        self.invoked = False

    def __get__(self, obj, typ):
        return self.val

    def __set__(self, obj, val):
        self.invoked = True


class StoreAttrCacheTests(unittest.TestCase):
    def test_data_descr_attached(self):
        class Base:  # noqa: B903
            def __init__(self, x):
                self.foo = x

        obj = Base(100)

        # Uncached
        set_foo(obj, 200)
        # Cached
        set_foo(obj, 200)
        self.assertEqual(obj.foo, 200)

        # Attaching a data descriptor to the type should invalidate the cache
        # and prevent future caching
        descr = DataDescr(300)
        Base.foo = descr
        set_foo(obj, 200)
        self.assertEqual(obj.foo, 300)
        self.assertTrue(descr.invoked)

        descr.invoked = False
        set_foo(obj, 400)
        self.assertEqual(obj.foo, 300)
        self.assertTrue(descr.invoked)

    def test_class_var(self):
        class Base:
            foo = 0

            def __init__(self, x):
                self.foo = x

        obj = Base(100)
        for i in range(3):
            set_foo(obj, i)
            self.assertEqual(obj.foo, i)
        self.assertEqual(Base.foo, 0)

        # Replacing the class variable with a data descriptor should invalidate
        # the cache.
        descr = DataDescr(300)
        Base.foo = descr
        set_foo(obj, 400)
        self.assertTrue(descr.invoked)
        self.assertEqual(obj.foo, 300)

    def test_non_data_descr(self):
        class Base:
            def foo(self):
                return "method"

        obj = Base()
        for i in range(3):
            set_foo(obj, i)
            self.assertEqual(obj.foo, i)
        self.assertEqual(Base().foo(), "method")

    def test_class_var_type_gains_set(self):
        class Marker:
            pass

        class Base:
            foo = Marker()

            def __init__(self, x):
                self.foo = x

        obj = Base(100)
        set_foo(obj, 200)
        set_foo(obj, 300)
        self.assertEqual(obj.foo, 300)

        # The class variable becomes a data descriptor without Base itself
        # being modified.
        stored = []
        Marker.__get__ = lambda self, obj, typ: "get"
        Marker.__set__ = lambda self, obj, val: stored.append(val)
        set_foo(obj, 400)
        self.assertEqual(stored, [400])
        self.assertEqual(obj.foo, "get")

    def test_swap_split_dict_with_combined(self):
        class Base:  # noqa: B903
            def __init__(self, x):
                self.foo = x

        obj = Base(100)

        # Uncached
        set_foo(obj, 200)
        # Cached
        set_foo(obj, 200)
        self.assertEqual(obj.foo, 200)

        # At this point obj should have a split dictionary for attribute
        # storage. We're going to swap it out with a combined dictionary
        # and verify that attribute stores still work as expected.
        d = {"foo": 300}
        obj.__dict__ = d
        set_foo(obj, 400)
        self.assertEqual(obj.foo, 400)
        self.assertEqual(d["foo"], 400)

    def test_swap_combined_dict_with_split(self):
        class Base:  # noqa: B903
            def __init__(self, x):
                self.foo = x

        # Swap out obj's dict with a combined dictionary. Priming the IC
        # for set_foo will result in it expecting a combined dictionary
        # for instances of type Base.
        obj = Base(100)
        obj.__dict__ = {"foo": 100}
        # Uncached
        set_foo(obj, 200)
        # Cached
        set_foo(obj, 200)
        self.assertEqual(obj.foo, 200)

        # obj2 should have a split dictionary used for attribute storage
        # which will result in a cache miss in the IC
        obj2 = Base(300)
        set_foo(obj2, 400)
        self.assertEqual(obj2.foo, 400)

    def test_split_dict_no_slot(self):
        class Base:
            pass

        # obj is a split dict
        obj = Base()
        obj.quox = 42

        # obj1 is no longer split, but the assignment
        # didn't go through Cix_PyObjectDict_SetItem, so the type
        # still has a valid CACHED_KEYS
        obj1 = Base()
        obj1.__dict__["other"] = 100

        # now we try setting foo on obj1, do the set on obj1
        # while setting up the cache, but attempt to create a cache
        # with an invalid val_offset because there's no foo
        # entry in the cached keys.
        set_foo(obj1, 300)
        self.assertEqual(obj1.foo, 300)

        set_foo(obj, 400)
        self.assertEqual(obj1.foo, 300)


def make_frozen_keys_type():
    """Create a type whose shared keys stop growing after two keys, and
    instances of it: frozen[0] has an attribute that's not in the shared keys,
    the rest still use the shared keys."""

    class Frozen:
        def __init__(self):
            self.a = 1

    # Each new instance shrinks the room left in the shared keys.
    objs = [Frozen() for _ in range(40)]
    # This takes the last free slot, so "c" never makes it into the shared keys.
    objs[0].b = 2
    objs[0].c = 3
    return Frozen, objs


class FrozenSharedKeysTests(unittest.TestCase):
    """Attributes that can't be added to a type's shared keys, even though the
    shared keys aren't full."""

    def test_load(self):
        _, objs = make_frozen_keys_type()

        @cinder_support.failUnlessJITCompiled
        def get_c(o):
            return o.c

        for _ in range(3):
            self.assertEqual(get_c(objs[0]), 3)
            with self.assertRaises(AttributeError):
                get_c(objs[1])
        objs[1].c = 5
        self.assertEqual(get_c(objs[1]), 5)
        self.assertEqual(get_c(objs[0]), 3)

    def test_store(self):
        _, objs = make_frozen_keys_type()

        @cinder_support.failUnlessJITCompiled
        def set_c(o, val):
            o.c = val

        for i in range(3):
            set_c(objs[0], i)
            set_c(objs[1], i + 10)
            self.assertEqual(objs[0].c, i)
            self.assertEqual(objs[1].c, i + 10)
            self.assertEqual(vars(objs[1])["c"], i + 10)
        self.assertEqual(objs[1].a, 1)

    def test_delete_then_load(self):
        _, objs = make_frozen_keys_type()

        @cinder_support.failUnlessJITCompiled
        def get_c(o):
            return o.c

        self.assertEqual(get_c(objs[0]), 3)
        self.assertEqual(get_c(objs[0]), 3)
        del objs[0].c
        with self.assertRaises(AttributeError):
            get_c(objs[0])

    def test_type_attr_added_after_caching(self):
        Frozen, objs = make_frozen_keys_type()

        @cinder_support.failUnlessJITCompiled
        def get_c(o):
            return o.c

        @cinder_support.failUnlessJITCompiled
        def set_c(o, val):
            o.c = val

        self.assertEqual(get_c(objs[0]), 3)
        set_c(objs[0], 4)
        self.assertEqual(get_c(objs[0]), 4)

        descr = DataDescr(300)
        Frozen.c = descr
        self.assertEqual(get_c(objs[0]), 300)
        set_c(objs[0], 5)
        self.assertTrue(descr.invoked)
        self.assertEqual(get_c(objs[0]), 300)
        self.assertEqual(vars(objs[0])["c"], 4)


class MetaclassGetAttrCacheTests(unittest.TestCase):
    """Tests for inline cache behavior with metaclass __getattr__.

    Regression tests for a bug where the JIT inline cache for LOAD_ATTR
    incorrectly cached a __getattr__ dispatch for class objects whose metaclass
    defines __getattr__, skipping MRO lookup for inherited class attributes.

    The correct behavior is:
    1. Inherited attributes should be found via MRO (type_getattro), NOT via
       metaclass __getattr__.
    2. Truly missing attributes should call metaclass __getattr__.
    """

    def test_metaclass_getattr_inherited_attr(self):
        """Inherited class attributes must be found via MRO, not metaclass
        __getattr__, even after the IC is populated."""

        class MyMeta(type):
            def __getattr__(cls, item):
                raise AttributeError(item)

        class Base(metaclass=MyMeta):
            inherited_attr = False

        class Child(Base):
            pass

        @cinder_support.failUnlessJITCompiled
        def get_inherited(cls):
            return cls.inherited_attr

        # Uncached - should find via MRO
        self.assertFalse(get_inherited(Child))
        # Cached - should still find via MRO, not call MyMeta.__getattr__
        self.assertFalse(get_inherited(Child))
        # Run enough iterations to thoroughly exercise the IC
        for _ in range(100):
            self.assertFalse(get_inherited(Child))

    def test_metaclass_getattr_missing_attr(self):
        """Truly missing attributes should call metaclass __getattr__."""

        class MyMeta(type):
            def __getattr__(cls, item):
                return f"meta_fallback:{item}"

        class Base(metaclass=MyMeta):
            existing = True

        class Child(Base):
            pass

        @cinder_support.failUnlessJITCompiled
        def get_missing(cls):
            return cls.nonexistent

        # Should call MyMeta.__getattr__
        self.assertEqual(get_missing(Child), "meta_fallback:nonexistent")
        self.assertEqual(get_missing(Child), "meta_fallback:nonexistent")
        for _ in range(100):
            self.assertEqual(get_missing(Child), "meta_fallback:nonexistent")

    def test_metaclass_getattr_pydantic_pattern(self):
        """Reproduces the Pydantic pattern that triggered the production
        outage: metaclass with __getattr__ + inherited boolean class attribute.

        This mimics Pydantic's ModelMetaclass and BaseModel pattern where
        __pydantic_root_model__ is defined on BaseModel and inherited by
        child models."""

        class ModelMeta(type):
            def __getattr__(cls, item):
                raise AttributeError(item)

        class BaseModel(metaclass=ModelMeta):
            __pydantic_root_model__ = False

        class UserModel(BaseModel):
            pass

        class RootModel(BaseModel):
            __pydantic_root_model__ = True

        @cinder_support.failUnlessJITCompiled
        def is_root_model(cls):
            return cls.__pydantic_root_model__

        # UserModel inherits __pydantic_root_model__ = False from BaseModel
        self.assertFalse(is_root_model(UserModel))
        self.assertFalse(is_root_model(UserModel))

        # RootModel overrides it to True
        self.assertTrue(is_root_model(RootModel))
        self.assertTrue(is_root_model(RootModel))

        # After IC is populated for one type, the other should still work
        for _ in range(100):
            self.assertFalse(is_root_model(UserModel))
            self.assertTrue(is_root_model(RootModel))

    def test_metaclass_getattr_mixed_access(self):
        """Test that the IC correctly handles a mix of inherited and missing
        attributes when a metaclass defines __getattr__."""

        class MyMeta(type):
            def __getattr__(cls, item):
                return f"meta:{item}"

        class Base(metaclass=MyMeta):
            class_attr = 42

        class Child(Base):
            own_attr = 100

        @cinder_support.failUnlessJITCompiled
        def get_class_attr(cls):
            return cls.class_attr

        @cinder_support.failUnlessJITCompiled
        def get_own_attr(cls):
            return cls.own_attr

        @cinder_support.failUnlessJITCompiled
        def get_missing_attr(cls):
            return cls.totally_missing

        # Inherited attribute via MRO
        for _ in range(100):
            self.assertEqual(get_class_attr(Child), 42)

        # Own attribute
        for _ in range(100):
            self.assertEqual(get_own_attr(Child), 100)

        # Missing attribute -> metaclass __getattr__
        for _ in range(100):
            self.assertEqual(get_missing_attr(Child), "meta:totally_missing")

    def test_metaclass_getattr_does_not_affect_instances(self):
        """Metaclass __getattr__ should not interfere with instance attribute
        access on instances of the class."""

        class MyMeta(type):
            def __getattr__(cls, item):
                return f"meta:{item}"

        class MyClass(metaclass=MyMeta):
            class_val = "from_class"

            def __init__(self):
                self.inst_val = "from_instance"

        @cinder_support.failUnlessJITCompiled
        def get_inst_val(obj):
            return obj.inst_val

        @cinder_support.failUnlessJITCompiled
        def get_class_val(obj):
            return obj.class_val

        obj = MyClass()
        # Instance attribute lookup should work normally
        for _ in range(100):
            self.assertEqual(get_inst_val(obj), "from_instance")
            self.assertEqual(get_class_val(obj), "from_class")


class GetAttrMutationTests(unittest.TestCase):
    """Tests that the IC correctly handles mutations to __getattr__ after
    the cache has been populated.

    The type watcher system should invalidate IC entries when __getattr__
    is added or removed, ensuring correct behavior even after mutation.
    """

    def test_add_getattr_after_ic_populated(self):
        """Adding __getattr__ to a class after the IC has cached attribute
        lookups should not break anything. The IC should be invalidated and
        subsequent lookups should use __getattr__ for missing attributes."""

        class C:
            def __init__(self):
                self.x = 42

        @cinder_support.failUnlessJITCompiled
        def get_x(o):
            return o.x

        @cinder_support.failUnlessJITCompiled
        def get_missing(o):
            return o.missing

        c = C()
        # Populate IC
        self.assertEqual(get_x(c), 42)
        self.assertEqual(get_x(c), 42)
        # Missing attr raises AttributeError
        with self.assertRaises(AttributeError):
            get_missing(c)

        # Now add __getattr__ to the class
        C.__getattr__ = lambda self, name: f"fallback:{name}"

        # Existing attribute should still work
        self.assertEqual(get_x(c), 42)
        # Missing attribute should now use __getattr__
        self.assertEqual(get_missing(c), "fallback:missing")

    def test_remove_getattr_after_ic_populated(self):
        """Removing __getattr__ from a class after the IC has cached lookups
        that used __getattr__ should invalidate the cache. Subsequent lookups
        for missing attributes should raise AttributeError."""

        class C:
            def __init__(self):
                self.x = 42

            def __getattr__(self, name):
                return f"fallback:{name}"

        @cinder_support.failUnlessJITCompiled
        def get_x(o):
            return o.x

        @cinder_support.failUnlessJITCompiled
        def get_missing(o):
            return o.missing

        c = C()
        # Populate IC with __getattr__ active
        self.assertEqual(get_x(c), 42)
        self.assertEqual(get_x(c), 42)
        self.assertEqual(get_missing(c), "fallback:missing")
        self.assertEqual(get_missing(c), "fallback:missing")

        # Remove __getattr__
        del C.__getattr__

        # Existing attribute should still work
        self.assertEqual(get_x(c), 42)
        # Missing attribute should now raise
        with self.assertRaises(AttributeError):
            get_missing(c)

    def test_replace_getattr_after_ic_populated(self):
        """Replacing __getattr__ with a different implementation after the IC
        has cached should use the new implementation."""

        class C:
            def __init__(self):
                self.x = 42

            def __getattr__(self, name):
                return f"old:{name}"

        @cinder_support.failUnlessJITCompiled
        def get_missing(o):
            return o.missing

        c = C()
        # Populate IC
        self.assertEqual(get_missing(c), "old:missing")
        self.assertEqual(get_missing(c), "old:missing")

        # Replace __getattr__
        C.__getattr__ = lambda self, name: f"new:{name}"

        self.assertEqual(get_missing(c), "new:missing")

    def test_add_getattr_to_base_after_ic_populated(self):
        """Adding __getattr__ to a base class after the IC has cached lookups
        on a derived class should invalidate the cache."""

        class Base:
            pass

        class Derived(Base):
            def __init__(self):
                self.x = 42

        @cinder_support.failUnlessJITCompiled
        def get_x(o):
            return o.x

        @cinder_support.failUnlessJITCompiled
        def get_missing(o):
            return o.missing

        d = Derived()
        # Populate IC
        self.assertEqual(get_x(d), 42)
        self.assertEqual(get_x(d), 42)
        with self.assertRaises(AttributeError):
            get_missing(d)

        # Add __getattr__ on the base class
        Base.__getattr__ = lambda self, name: f"base_fallback:{name}"

        # Existing attribute should still work
        self.assertEqual(get_x(d), 42)
        # Missing attribute should now use Base.__getattr__
        self.assertEqual(get_missing(d), "base_fallback:missing")

    def test_add_getattr_with_data_descriptor(self):
        """Adding __getattr__ to a class that has a data descriptor cached
        in the IC should work correctly. If the descriptor raises
        AttributeError, __getattr__ should be used as fallback."""

        class RaisingDescr:
            def __get__(self, obj, cls):
                raise AttributeError("descr error")

            def __set__(self, obj, val):
                pass

        class C:
            x = RaisingDescr()

        @cinder_support.failUnlessJITCompiled
        def get_x(o):
            return o.x

        c = C()
        # Without __getattr__, descriptor error propagates
        with self.assertRaises(AttributeError):
            get_x(c)

        # Add __getattr__
        C.__getattr__ = lambda self, name: f"fallback:{name}"

        # Now the descriptor error should be caught and __getattr__ called
        self.assertEqual(get_x(c), "fallback:x")
        self.assertEqual(get_x(c), "fallback:x")

    def test_remove_getattr_with_data_descriptor(self):
        """Removing __getattr__ from a class that has a data descriptor that
        raises AttributeError. After removal, the error should propagate."""

        class RaisingDescr:
            def __get__(self, obj, cls):
                raise AttributeError("descr error")

            def __set__(self, obj, val):
                pass

        class C:
            x = RaisingDescr()

            def __getattr__(self, name):
                return f"fallback:{name}"

        @cinder_support.failUnlessJITCompiled
        def get_x(o):
            return o.x

        c = C()
        # With __getattr__, descriptor error is caught
        self.assertEqual(get_x(c), "fallback:x")
        self.assertEqual(get_x(c), "fallback:x")

        # Remove __getattr__
        del C.__getattr__

        # Now the descriptor error should propagate
        with self.assertRaises(AttributeError):
            get_x(c)

    def test_add_getattr_with_instance_dict_miss(self):
        """Adding __getattr__ after the IC has cached split dict lookups
        where the attribute may not be in the instance dict."""

        class C:
            pass

        @cinder_support.failUnlessJITCompiled
        def get_foo(o):
            return o.foo

        c = C()
        # Populate IC - attribute is missing, raises
        with self.assertRaises(AttributeError):
            get_foo(c)

        # Add the attribute to the instance
        c.foo = 100
        self.assertEqual(get_foo(c), 100)

        # Remove instance attribute and add __getattr__
        del c.foo
        C.__getattr__ = lambda self, name: f"dynamic:{name}"

        self.assertEqual(get_foo(c), "dynamic:foo")

    def test_add_getattribute_invalidates_getattr_ic(self):
        """Adding a custom __getattribute__ to a class that has __getattr__
        cached in the IC should invalidate the cache. The hookUsesGenericGetAttr
        check at fill time should reject re-caching with the custom
        __getattribute__."""

        class C:
            def __init__(self):
                self.x = 42

            def __getattr__(self, name):
                return f"fallback:{name}"

        @cinder_support.failUnlessJITCompiled
        def get_x(o):
            return o.x

        @cinder_support.failUnlessJITCompiled
        def get_missing(o):
            return o.missing

        c = C()
        # Populate IC
        self.assertEqual(get_x(c), 42)
        self.assertEqual(get_missing(c), "fallback:missing")

        # Add custom __getattribute__ - this changes the semantics
        def custom_getattribute(self, name):
            return f"custom:{name}"

        C.__getattribute__ = custom_getattribute

        # Now all attribute access should go through custom __getattribute__
        self.assertEqual(get_x(c), "custom:x")
        self.assertEqual(get_missing(c), "custom:missing")


class MetaclassDescriptorTypeAttrCacheTests(unittest.TestCase):
    def test_metaclass_attr_becomes_data_descriptor(self):
        class Descriptor:
            pass

        class Metaclass(type):
            attribute = Descriptor()

        class Class(metaclass=Metaclass):
            attribute = True

        @cinder_support.failUnlessJITCompiled
        def get_attribute(cls):
            return cls.attribute

        for _ in range(3):
            self.assertTrue(get_attribute(Class))

        # Changes neither Class nor Metaclass, but the metaclass attribute is
        # now a data descriptor and takes precedence over Class.attribute.
        setattr(Descriptor, "__get__", lambda self, instance, owner: False)
        setattr(Descriptor, "__set__", lambda self, instance, value: None)

        self.assertFalse(get_attribute(Class))


class ImmutableHeapTypeCacheTests(unittest.TestCase):
    """Caches keyed on an immutable heap type must be invalidated when the type
    changes through a mutable base, and when it is freed and a new type is
    allocated at the same address."""

    @staticmethod
    def make_frozen_class(i):
        class C:
            @property
            def value(self):
                return i

            def method(self):
                return i

        return cinderx.freeze_type(C)

    def test_mutable_base_modified(self):
        class Base:
            value = 1

            def method(self):
                return 1

        class Sub(Base):
            pass

        cinderx.freeze_type(Sub)

        @cinder_support.failUnlessJITCompiled
        def get_value(o):
            return o.value

        @cinder_support.failUnlessJITCompiled
        def call_method(o):
            return o.method()

        obj = Sub()
        for _ in range(3):
            self.assertEqual(get_value(obj), 1)
            self.assertEqual(call_method(obj), 1)

        Base.value = 2
        Base.method = lambda self: 2
        self.assertEqual(get_value(obj), 2)
        self.assertEqual(call_method(obj), 2)

    def test_type_freed_and_recreated(self):
        @cinder_support.failUnlessJITCompiled
        def get_value(o):
            return o.value

        @cinder_support.failUnlessJITCompiled
        def call_method(o):
            return o.method()

        for i in range(100):
            obj = self.make_frozen_class(i)()
            self.assertEqual(get_value(obj), i)
            self.assertEqual(call_method(obj), i)
            del obj
            gc.collect()
