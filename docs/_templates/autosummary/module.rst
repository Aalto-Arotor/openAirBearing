{{ fullname | escape | underline }}

{% if modules %}
.. automodule:: {{ fullname }}
   :no-members:

.. autosummary::
   :toctree:
   :template: autosummary/module.rst
   :recursive:
{% for item in modules %}
   {{ item }}
{%- endfor %}
{% else %}
.. automodule:: {{ fullname }}
{% endif %}
