Getting Help & Contributing
===========================

Help
~~~~

For updates and general help with synthesizer we have a dedicated Slack page. Please email <cosmos dot synthesizer at gmail dot com> for a sign up link.

If you wish to report an issue with synthesizer, please `raise an issue <https://github.com/synthesizer-project/synthesizer/issues>`_ on Github.

Contributing
~~~~~~~~~~~~

Please feel free to submit issues and pull requests to this repository.
The GitHub workflow will automatically run `Ruff <https://github.com/astral-sh/ruff>`_ on any contributions; builds that fail these tests will not be accepted. Further notes on code style are detailed below.

AI usage
--------

We encourage the use of AI tools when they help with development and productivity. However, this needs a clear definition of what we will and will not accept in Synthesizer. Our policy can be best summarised as: "by all means use AI tools to improve your contributions to Synthesizer, but do not expect slop for the sake of contributions to be accepted". For a more detailed outline see our `AI policy <https://github.com/synthesizer-project/synthesizer/blob/main/AI_POLICY.md>`_.

Settting up your development environment
----------------------------------------

To begin developing in Synthesizer first set up a new environment.

.. code-block:: bash

   python3 -m venv synth-dev-env
   source synth-dev-env/bin/activate

You can then clone the repo and install it in editable mode with the extra development dependencies.

.. code-block:: bash

   git clone https://github.com/synthesizer-project/synthesizer.git
   cd synthesizer
   pip install -e .[dev]

Note: if you are planning to build the docs locally you'll also need to include the ``docs`` dependency group.

Test data
---------

To run existing examples or docs and add new ones, you'll need test data, provided `here <https://synthesizer-project.github.io/synthesizer/getting_started/downloading_grids.html#downloading-the-test-grid>`__. This can be downloaded through the command line interface. Run the following at the root of the Synthesizer repo.

.. code-block:: bash
   
   synthesizer-download --test-grids --dust-grid -d tests/test_grid
   synthesizer-download --camels-data -d tests/data


These commands will store the test data in the ``tests`` directory at the root of the repo; all examples expect this data to reside in this location.

Setting up pre-commit hooks
---------------------------

Once you have developed your new functionality, you'll want to commit it to the repo. We employ a pre-commit hook to ensure any code you commit will pass our tests and you won't be stuck with a failing Pull Request. This pre-commit hook will guard against files containing merge conflict strings, check case conflicts in file names, guard against the committing of large files, sanitise Jupyter notebooks (using ``nb-clean``) and, most importantly, will run ``ruff`` in both linter and formatter mode.

This requires a small amount of set-up on your part, some of which was done when you installed the optional development dependencies above. The rest of the setup just requires you run

.. code-block:: bash

   pre-commit install


at the root of the repo to activate the pre-commit hooks.

If you would like to test whether it works you can run ``pre-commit run --all-files`` to run the pre-commit hook on the whole repo. You should see each stage complete without issue in a clean clone.

Using Ruff
----------


We use `Ruff <https://github.com/astral-sh/ruff>`_ for both linting and formatting. Assuming you installed the development dependencies (if not you can install ``ruff`` with pip: ``pip install ruff``), you can run the linting with ``ruff check`` and the formatting with ``ruff format`` (each followed by the files to consider).

The ``ruff`` configuration is defined in our ``pyproject.toml`` so there's no need to configure it yourself, we've made all the decisions for you (for better or worse). Any merge request will be checked with the ``ruff`` linter and must pass before being eligable to merge.

Note that using the pre-commit hook will mean all of this is done automatically for you.

Style guide
-----------

All new PRs should follow these guidelines. We adhere to the PEP-8 style guide, and as described above this is verified with ``ruff``.

We use the `Google docstring format <https://google.github.io/styleguide/pyguide.html#s3.8-comments-and-docstrings>`_.

Some specific examples of common style issues:

- Do not use capitalised single letters for attributes. For example, ``T`` could be transmission or temperature. Instead, one should write out the full word.
- Operators should be surrounded by whitespace.
- We use ``get_`` and/or ``calculate_`` nomenclature for methods that perform a calculation and return the result to the user.
- Variables should adhere to ``snake_case`` style while class names should be in ``PascalCase``.
- Block comments should have their first letter capitalised, i.e.

.. code-block:: python

   # This is a block comment
   x = y

- While inline comments should be preceded by two whitespaces and start with a lowercase letter, i.e.

.. code-block:: python
   
   z = x * 2  # this is an inline comment

- Inheritance should use ``Parent.__init__`` instansiation of the parent class over ``super()`` for clarity. While this is against the usual guidelines, we feel this is clearer for new users and developers, and is therefore worth the exception.

What belongs in the repository
------------------------------

The Synthesizer repository should only contain source code, tests, documentation sources (reStructuredText, notebooks and example scripts) and the configuration needed to build and run them. Keeping binary files out keeps clones small and the history clean.

**Data never belongs in the repository.** This applies to all data files, big or small: grids, simulation outputs, test data, HDF5/FITS/NumPy/CSV files, profiling outputs and the like. Data needed by tests, examples or the documentation should be hosted externally and fetched with ``synthesizer-download`` (see `Test data`_).

**Plots, images and other static assets belong in** `synventory <https://github.com/synthesizer-project/synventory>`_. This includes documentation figures, logos and branding, diagrams, publication thumbnails and profiling/scaling plots. Add the file to the appropriate directory in synventory (e.g. ``branding/``, ``diagrams/``, ``profiling/``, ``publications/``) and reference it from the documentation by its raw URL:

.. code-block:: rst

   .. image:: https://raw.githubusercontent.com/synthesizer-project/synventory/main/diagrams/synthesizer_flowchart.png

Figures produced by notebooks and ``plot_*.py`` examples are generated when the documentation is built, so they should not be saved to disk or committed anywhere.

The pre-commit hooks (see `Setting up pre-commit hooks`_) offer some protection against accidentally committing files that shouldn't be included: the ``check-added-large-files`` hook will reject any newly added file over 500 kB. This is only a safety net though, small data files and images will pass straight through, so please check what you are staging before you commit.

Development documentation 
-------------------------

The `published documentation <https://synthesizer-project.github.io/synthesizer/>`_ reflects the current distribution available on PyPI. If you would like to see the current development version in your branch or the main branch, you will have to build the documentation locally. To do so, navigate to the ``docs`` directory and run:

.. code-block:: bash

   make clean; make html
   
This will build a local copy of the documentation representative of the currently checked out branch in the ``build`` directory.

Contributing to the Documentation
---------------------------------

The Synthesizer documentation is written in a combination of reStructuredText, Jupyter notebooks and Python scripts.
Adding content should be relatively simple if you follow the instructions below.

Adding notebooks
~~~~~~~~~~~~~~~~

To add Jupyter notebooks to the documentation:

1. Add your Jupyter notebook to the ``source`` directory. Make sure that you 'Restart Kernel and run all cells' to ensure that the notebook is producing up to date, consistent outputs.
2. Add your notebook to the relevant toctree. See below for an example toctree. Each toctree is contained within a Sphinx ``.rst`` file in each documentation source directory. The top-level file is ``source/index.rst``. If your file is in a subfolder, you need to update the ``.rst`` file in that directory.

- If you're creating a new sub-directory of documentation, you will need to carry out a couple more steps:

1.  Create a new ``.rst`` file in that directory
2.  Update ``source/index.rst`` with the path to that ``.rst`` file
3.  Add a line to the ``_pytest_`` section of ``.github/workflows/python-app.yml`` to add the notebooks to the testing suite. It should look something like this


.. code-block:: yaml

        name: Test with pytest
          run: |
             pytest
             pytest --nbmake docs/source/*.ipynb
             pytest --nbmake docs/source/cosmo/*.ipynb
             pytest --nbmake docs/source/grids/*.ipynb
             pytest --nbmake docs/source/imaging/*.ipynb
             pytest --nbmake docs/source/parametric/*.ipynb
             pytest --nbmake docs/source/your_new_directory/*.ipynb

Example toctree:

.. code-block:: rst

    .. toctree::
       :maxdepth: 2
       :caption: Contents

       installation
       grids/grids
       parametric/parametric
       cosmo/cosmo
       imaging/imaging
       filters
       grid_generation

Adding example scripts
~~~~~~~~~~~~~~~~~~~~~~~

The ``examples/`` top level directory contains a number of self-contained example scripts (Python, ``.py``) for particular use cases that may not belong in the main documentation, but are still useful for many users. We use the `sphinx-gallery <https://sphinx-gallery.github.io/stable/index.html>`_ extension to build a gallery of our examples in the documentation. A helpful side effect of this is that we can use the examples suite as a further test suite of more advanced use cases (though this requires certain conventions to be followed, see below)

**Important**: If an example is named ``plot_*.py``, then ``sphinx-gallery`` will attempt to run the script and use any images generated in the gallery thumbnail. Images should be generated using ``plt.show()`` and not saved to disk. If examples are not preceded with ``plot_``, then they will **not** be run when compiling the documentation, and no errors will be caught.

Each script (``.py``) should have a top-level docstring written in reST, with a header. Examples that do not will fail the automated build process. Further details are provided `here <https://sphinx-gallery.github.io/stable/syntax.html>`__. For example:

.. code-block:: python 

    """
    "This" is my example-script
    ===========================

    This example doesn't do much, it just makes a simple plot
    """

Subfolders of examples should contain a ``README.rst`` with a section heading (please follow the template in other subfolders).

Debugging C development
-----------------------

If you are writing C extensions for Synthesizer you ran include debugging checks and optionally activate them using the ``WITH_DEBUGGING_CHECKS`` preprocessor directive. To use this wrap the debugging code in an ifdef:

.. code-block:: c

   #ifdef WITH_DEBUGGING_CHECKS
   debugging code...
   #endif

To activate debugging checks, install with ``WITH_DEBUGGING_CHECKS=1 pip install .``.

It is also advisable to turn warnings into errors by including ``-Werror`` in the CFLAGS; however, the Python source code itself will fail with this turned on for some compilers because it does produce some warnings (observed with gcc). Keep this in mind. We provide a ``RUTHLESS`` config option which will treat warnings as errors. 

Becoming a core member
----------------------

In the event of "significant and ongoing contribution to the project" we will invite the contributor to become a full member of the core team. This could be contributing sufficiently large new functionality into Synthesizer itself, maintaining existing functionality through ongoing code review and bug fixes, or developing a new package in the Synthesizer "family". Core membership does not impart much beyond a warm fuzzy feeling, a front row seat to internal arguments in ``#core``, and "Member" status in the Synthesizer GitHub Organisation, but we state this here as a clear threshold for those interested.
