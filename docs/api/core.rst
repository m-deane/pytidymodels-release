py-core
=======

..
   api-read-next:start

``py_core`` sits under the other packages and imports none of them.

* :doc:`Core concepts <../user_guide/concepts>`
* Textbook chapter ``37-submodule-deep-dives`` (Submodule deep dives)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   _deep_freeze_dict(d, lists_to_tuples: bool = True) -> mappingproxy
       Recursively freeze a mapping (truly deep). Nested dicts become MappingProxyType — including dicts reached *through* a list/tuple element — so callers cannot mutate a dict reached via a list element (e.g. ''args['monot...
   _deep_freeze_value(v, lists_to_tuples: bool = True)
       Deep-freeze a single value. - dict / Mapping → MappingProxyType (recursively frozen) - list / tuple / array-like → if ''lists_to_tuples'' (default), become a tuple (np.ndarray, pd.Index, with each element recursively...
   _unfreeze(val)
       Recursively unwrap unpicklable MappingProxyType wrappers, PRESERVING sequence type. Used by ''__getstate__'' to produce a picklable state dict: the only thing that must be removed is ''MappingProxyType'' (which pickle...
   list_models() -> 'List[Dict[str, Any]]'
       Model identity rows. Keys: name, engines, category, factory.
   list_steps() -> 'List[Dict[str, Any]]'
       Recipe-step identity rows. Keys: name, module, supervised.

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autofunction:: py_core._deep_freeze_dict

.. autofunction:: py_core._deep_freeze_value

.. autofunction:: py_core._unfreeze

.. autofunction:: py_core.list_models

.. autofunction:: py_core.list_steps

..
   api-autodoc-missing:end
