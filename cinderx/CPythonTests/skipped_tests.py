# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Tests excluded from the buckified Tier 1 CPython suite.

These fail under `python_unittest`, mostly because its PAR environment differs
from the regrtest runner. Entries are grouped by observed cause. Class and module
entries cover families whose failing member varies with batch composition.
Tests in the runner's shared skip lists are excluded separately by `_support.py`.

Not every entry has been triaged individually. Check removals against:

    buck test @fbcode//mode/opt fbcode//cinderx/CPythonTests:cpython-tests-314-x64
"""

SKIPPED_TESTS: frozenset[str] = frozenset(
    {
        # -- subprocess --
        #   Re-invoke sys.executable, the PAR's launcher binary, in ways that
        #   `export_runtime_env` cannot cover: with -E or -I passed explicitly (so
        #   the child misses the bundled stdlib and fails with
        #   ModuleNotFoundError: 'test'), from a copy of the binary that cannot
        #   find its shared libraries, or while asserting on its name.
        "test.test_argparse.TestProgName.test_directory",
        "test.test_argparse.TestProgName.test_directory_compiled",
        "test.test_argparse.TestProgName.test_directory_in_zipfile",
        "test.test_argparse.TestProgName.test_directory_in_zipfile_compiled",
        "test.test_argparse.TestProgName.test_module",
        "test.test_argparse.TestProgName.test_module_compiled",
        "test.test_argparse.TestProgName.test_package",
        "test.test_argparse.TestProgName.test_package_compiled",
        "test.test_argparse.TestProgName.test_zipfile",
        "test.test_argparse.TestProgName.test_zipfile_compiled",
        "test.test_asyncio.test_base_events.BaseEventLoopTests.test_env_var_debug",
        "test.test_asyncio.test_tasks.CoroutineGatherTests.test_env_var_debug",
        "test.test_asyncio.test_tasks.FutureGatherTests.test_env_var_debug",
        "test.test_atexit.GeneralTest.test_general",
        "test.test_audit.AuditTest.test_basic",
        "test.test_audit.AuditTest.test_block_add_hook",
        "test.test_audit.AuditTest.test_block_add_hook_baseexception",
        "test.test_audit.AuditTest.test_ctypes_call_function",
        "test.test_audit.AuditTest.test_excepthook",
        "test.test_audit.AuditTest.test_gc",
        "test.test_audit.AuditTest.test_marshal",
        "test.test_audit.AuditTest.test_mmap",
        "test.test_audit.AuditTest.test_monkeypatch",
        "test.test_audit.AuditTest.test_not_in_gc",
        "test.test_audit.AuditTest.test_open",
        "test.test_audit.AuditTest.test_pickle",
        "test.test_audit.AuditTest.test_posixsubprocess",
        "test.test_audit.AuditTest.test_socket",
        "test.test_audit.AuditTest.test_sqlite3",
        "test.test_audit.AuditTest.test_sys_getframe",
        "test.test_audit.AuditTest.test_sys_getframemodulename",
        "test.test_audit.AuditTest.test_sys_monitoring_register_callback",
        "test.test_audit.AuditTest.test_sys_remote_exec",
        "test.test_audit.AuditTest.test_syslog",
        "test.test_audit.AuditTest.test_threading",
        "test.test_audit.AuditTest.test_time",
        "test.test_audit.AuditTest.test_time_fail",
        "test.test_audit.AuditTest.test_unraisablehook",
        "test.test_class.TestInlineValues.test_detach_materialized_dict_no_memory",
        "test.test_eintr.EINTRTests.test_all",
        "test.test_external_inspection.TestGetStackTrace.test_async_global_awaited_by",
        "test.test_gc.GCTests.test_garbage_at_shutdown",
        "test.test_os.EnvironTests.test_putenv_unsetenv",
        "test.test_os.PseudoterminalTests.test_pipe_spawnl",
        "test.test_site.HelperFunctionsTests.test_s_option",
        "test.test_subprocess.ProcessTestCase.test_empty_env",
        "test.test_subprocess.ProcessTestCaseNoPoll.test_empty_env",
        "test.test_sysconfig.TestSysConfig.test_config_vars_depend_on_site_initialization",
        "test.test_sysconfig.TestSysConfig.test_config_vars_recalculation_after_site_initialization",
        "test.test_sysconfig.TestSysConfig.test_makefile_overwrites_config_vars",
        "test.test_sysconfig.TestSysConfig.test_paths_depend_on_site_initialization",
        "test.test_tempfile.TestMkstempInner.test_noinherit",
        "test.test_unicode.UnicodeTest.test_check_encoding_errors",
        "test.test_venv.BasicTest.test_multiprocessing_recursion",
        "test.test_venv.BasicTest.test_special_chars_bash",
        "test.test_venv.BasicTest.test_special_chars_csh",
        "test.test_venv.BasicTest.test_sysconfig",
        "test.test_venv.BasicTest.test_zippath_from_non_installed_posix",
        "test.test_zipimport.CompressedZipImportTestCase",
        "test.test_zipimport.UncompressedZipImportTestCase",
        # -- runtime env --
        #   Exercise the -I/-E detection that `export_runtime_env` overrides, or
        #   need a child started with -E/-I, which cannot find the bundled stdlib
        #   (upstream skips these once PYTHONHOME is required).
        "test.test_cmd_line.CmdLineTest.test_isolatedmode",
        "test.test_cmd_line.CmdLineTest.test_xoptions",
        "test.test_cmd_line.IgnoreEnvironmentTest.test_ignore_PYTHONHASHSEED",
        "test.test_cmd_line.IgnoreEnvironmentTest.test_ignore_PYTHONPATH",
        "test.test_cmd_line.IgnoreEnvironmentTest.test_sys_flags_not_set",
        "test.test_script_helper.TestScriptHelperEnvironment.test_interpreter_requires_environment_details",
        "test.test_script_helper.TestScriptHelperEnvironment.test_interpreter_requires_environment_false",
        "test.test_script_helper.TestScriptHelperEnvironment.test_interpreter_requires_environment_true",
        "test.test_tracemalloc.TestCommandLine.test_env_var_ignored_with_E",
        # -- permissions --
        #   Need privileges the test sandbox does not grant (Operation not permitted).
        "test.test_asyncio.test_events.EPollEventLoopTests.test_write_named_fifo_unread_data",
        "test.test_asyncio.test_events.PollEventLoopTests.test_write_named_fifo_unread_data",
        "test.test_asyncio.test_events.SelectEventLoopTests.test_write_named_fifo_unread_data",
        "test.test_asyncio.test_events.UnixPipeObjectSupportTests.test_read_fifo",
        "test.test_asyncio.test_events.UnixPipeObjectSupportTests.test_write_fifo",
        "test.test_glob.GlobTests.test_glob_named_pipe",
        "test.test_os.BytesFwalkTests.test_walk_named_pipe",
        "test.test_os.BytesFwalkTests.test_walk_named_pipe2",
        "test.test_os.BytesWalkTests.test_walk_named_pipe",
        "test.test_os.BytesWalkTests.test_walk_named_pipe2",
        "test.test_os.FwalkTests.test_walk_named_pipe",
        "test.test_os.FwalkTests.test_walk_named_pipe2",
        "test.test_os.WalkTests.test_walk_named_pipe",
        "test.test_os.WalkTests.test_walk_named_pipe2",
        "test.test_pathlib.PathSubclassTest.test_hardlink_to",
        "test.test_pathlib.PathTest.test_hardlink_to",
        "test.test_pathlib.PosixPathTest.test_hardlink_to",
        "test.test_posix.PosixTester.test_link_follow_symlinks",
        "test.test_shutil.TestRmTree.test_rmtree_on_named_pipe",
        "test.test_tarfile.TestExtractionFilters.test_modes",
        "test.test_tarfile.TestExtractionFilters.test_pipe",
        # -- locale --
        #   Assume a locale or filesystem encoding the test host does not provide.
        "test.test__locale._LocaleTests.test_alt_digits_nl_langinfo",
        "test.test__locale._LocaleTests.test_era_nl_langinfo",
        "test.test_c_locale_coercion.LocaleCoercionTests.test_LC_ALL_set_to_C",
        "test.test_c_locale_coercion.LocaleCoercionTests.test_PYTHONCOERCECLOCALE_not_set",
        "test.test_c_locale_coercion.LocaleCoercionTests.test_PYTHONCOERCECLOCALE_not_zero",
        "test.test_c_locale_coercion.LocaleCoercionTests.test_PYTHONCOERCECLOCALE_set_to_warn",
        "test.test_c_locale_coercion.LocaleCoercionTests.test_PYTHONCOERCECLOCALE_set_to_zero",
        "test.test_cmd_line_script.CmdLineTest.test_non_ascii",
        "test.test_ntpath.NtCommonTest.test_nonascii_abspath",
        "test.test_os.Pep383Tests.test_listdir",
        "test.test_os.Pep383Tests.test_open",
        "test.test_os.Pep383Tests.test_stat",
        "test.test_os.Pep383Tests.test_statvfs",
        "test.test_posixpath.PosixCommonTest.test_nonascii_abspath",
        "test.test_sys.TestRemoteExec.test_remote_exec_undecodable",
        "test.test_unicode_file.TestUnicodeFiles.test_directories",
        "test.test_unicode_file.TestUnicodeFiles.test_single_files",
        # -- filesystem --
        #   Assume a writable layout the scratch working directory does not match.
        "test.test_cmd_line_script.CmdLineTest.test_script_abspath",
        "test.test_cppext",
        "test.test_fstring.TestCase.test_filename_in_syntaxerror",
        "test.test_mailbox.TestMaildir.test_clean",
        # st_mtime_ns went backwards between two touches on this filesystem.
        "test.test_pathlib.PathSubclassTest.test_touch_common",
        "test.test_pathlib.PathTest.test_touch_common",
        "test.test_pathlib.PosixPathTest.test_touch_common",
        "test.test_shutil.TestArchives",
        "test.test_subprocess.ProcessTestCase.test_cwd_with_relative_arg",
        # -- program name (2) --
        #   argparse takes `prog` from sys.argv[0], which under a PAR is the
        #   target name. These assert on exact usage-line wrapping, so they pass
        #   or fail depending on how long that name happens to be -- they fail
        #   for cpython-tests-312-prefork-model-x64 and pass for
        #   cpython-tests-312-x64.
        "test.test_argparse.TestParentParsers.test_groups_parents",
        "test.test_argparse.TestParentParsers.test_parent_help",
        # -- batch --
        #   Died alongside another test in the same TPX batch; each passes in isolation.
        "test.test_imaplib.ThreadedNetworkedTestsSSL.test_ssl_verified",
        "test.test_urlparse.UrlParseTestCase.test_attributes_bad_port",
        "test.test_urlparse.UrlParseTestCase.test_attributes_bad_scheme",
        "test.test_urlparse.UrlParseTestCase.test_roundtrips",
        "test.test_xml_etree.C14NTest.test_xml_c14n2",
        "test.test_xml_etree_c.C14NTest.test_xml_c14n2",
        # -- unclassified --
        #   Did not reproduce in the run this list was last derived from, but has
        #   failed in others -- these families rotate between sibling tests.
        "test.test_asyncio.test_runners.RunTests.test_asyncio_run_without_uncancel",
        "test.test_asyncio.test_runners.RunnerTests.test_interrupt_after_main_task_done",
        "test.test_asyncio.test_runners.RunnerTests.test_interrupt_call_soon",
        "test.test_asyncio.test_runners.RunnerTests.test_interrupt_wait",
        "test.test_audit.AuditTest.test_assert_unicode",
        "test.test_bytes.ByteArrayTest.test_check_encoding_errors",
        "test.test_bytes.BytesTest.test_check_encoding_errors",
        "test.test_calendar.CommandLineTestCase.test_help",
        "test.test_cext",
        "test.test_cmd_line.CmdLineTest.test_stdout_flush_at_shutdown",
        "test.test_cmd_line.CmdLineTest.test_xdev",
        "test.test_external_inspection.TestGetStackTrace.test_async_remote_stack_trace",
        "test.test_external_inspection.TestGetStackTrace.test_async_staggered_race_remote_stack_trace",
        "test.test_external_inspection.TestGetStackTrace.test_remote_stack_trace",
        "test.test_fstring.TestCase.test_gh139516",
        "test.test_gettext.FindTestCase",
        "test.test_os.UtimeTests",
        "test.test_pydoc.test_pydoc.PydocDocTest.test_synopsis_sourceless_empty_doc",
        "test.test_readline.TestReadline.test_gh123321_threadsafe",
        "test.test_site.ImportSideEffectTests.test_customization_modules_on_startup",
        "test.test_site._pthFileTests.test_underpth_basic",
        "test.test_site._pthFileTests.test_underpth_nosite_file",
        "test.test_str.StrTest.test_check_encoding_errors",
        "test.test_subprocess.ProcessTestCase.test_cwd_with_relative_executable",
        "test.test_subprocess.ProcessTestCaseNoPoll.test_cwd_with_relative_arg",
        "test.test_subprocess.ProcessTestCaseNoPoll.test_cwd_with_relative_executable",
        "test.test_subprocess.RunFuncTestCase.test_encoding_warning",
        "test.test_tabnanny.TestCommandLine.test_command_usage",
        "test.test_urllib2.HandlerTests.test_ftp_error",
        "test.test_urllibnet.urlopenNetworkTests.test_getcode",
        "test.test_utf8_mode.UTF8ModeTests.test_cmd_line",
        "test.test_utf8_mode.UTF8ModeTests.test_env_var",
        "test.test_utf8_mode.UTF8ModeTests.test_locale_getpreferredencoding",
        "test.test_utf8_mode.UTF8ModeTests.test_stdio",
        "test.test_utf8_mode.UTF8ModeTests.test_xoption",
    }
)
