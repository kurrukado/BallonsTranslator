#![cfg_attr(not(test), windows_subsystem = "windows")]

use std::ffi::OsString;
use std::io::{self, Write};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{self, Command, ExitCode, ExitStatus, Stdio};
use std::ptr::null;
use std::{env, fs};

const CREATE_NEW_CONSOLE: u32 = 0x0000_0010;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const MB_ICONERROR: u32 = 0x0000_0010;
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
const SYNCHRONIZE: u32 = 0x0010_0000;
const INFINITE: u32 = u32::MAX;
const WAIT_OBJECT_0: u32 = 0;

#[repr(C)]
#[derive(Default)]
struct JobBasicLimits {
    per_process_user_time_limit: i64,
    per_job_user_time_limit: i64,
    limit_flags: u32,
    minimum_working_set_size: usize,
    maximum_working_set_size: usize,
    active_process_limit: u32,
    affinity: usize,
    priority_class: u32,
    scheduling_class: u32,
}

#[repr(C)]
#[derive(Default)]
struct JobExtendedLimits {
    basic_limit_information: JobBasicLimits,
    io_counters: [u64; 6],
    process_memory_limit: usize,
    job_memory_limit: usize,
    peak_process_memory_used: usize,
    peak_job_memory_used: usize,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateJobObjectW(attributes: *const (), name: *const u16) -> RawHandle;
    fn SetInformationJobObject(job: RawHandle, class: i32, info: *const (), size: u32) -> i32;
    fn AssignProcessToJobObject(job: RawHandle, process: RawHandle) -> i32;
    fn GetCurrentProcess() -> RawHandle;
    fn OpenProcess(access: u32, inherit: i32, pid: u32) -> RawHandle;
    fn WaitForMultipleObjects(count: u32, handles: *const RawHandle, all: i32, timeout: u32)
    -> u32;
}

#[link(name = "user32")]
unsafe extern "system" {
    fn MessageBoxW(owner: *mut (), text: *const u16, caption: *const u16, flags: u32) -> i32;
}

fn main() -> ExitCode {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "--inpaint-worker") {
        supervise_inpaint_worker(&args[1..]);
    }

    if let Err(error) = launch(args) {
        let title: Vec<u16> = "BalloonsTranslator\0".encode_utf16().collect();
        let text: Vec<u16> = error.encode_utf16().chain([0]).collect();
        // SAFETY: Both UTF-16 strings are null-terminated and valid for the call.
        unsafe {
            MessageBoxW(
                std::ptr::null_mut(),
                text.as_ptr(),
                title.as_ptr(),
                MB_ICONERROR,
            )
        };
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn launch(args: Vec<OsString>) -> Result<(), String> {
    let executable = env::current_exe().map_err(|err| err.to_string())?;
    let root = executable
        .parent()
        .ok_or("Cannot locate the application folder.")?;
    let script = root.join("launch.py");
    if !script.is_file() {
        return Err(
            "Place BalloonsTranslator.exe in the application folder next to launch.py.".into(),
        );
    }

    let python = root.join(r"venv\Scripts\python.exe");
    let models = root.join(r"data\models");
    let ready = python.is_file()
        && models.join("lama_large_512px.ckpt").is_file()
        && (models.join("comictextdetector.pt").is_file()
            || models.join("comictextdetector.pt.onnx").is_file());
    let isolated_inpaint = args.iter().any(|arg| arg == "--isolated-inpaint");

    if !ready {
        if !root.join("start.bat").is_file() {
            return Err(
                "Setup is required. Restore start.bat in the application folder and try again."
                    .into(),
            );
        }
        if isolated_inpaint {
            return Err("Open BalloonsTranslator.exe without arguments to finish setup, then launch again with --isolated-inpaint.".into());
        }
        if !args.is_empty() {
            return Err("Open BalloonsTranslator.exe without arguments to finish setup, or use start.bat to pass command-line options.".into());
        }
        let cmd = env::var_os("SystemRoot")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .ok_or("Cannot locate the Windows system folder.")?
            .join(r"System32\cmd.exe");
        let status = Command::new(cmd)
            .args(["/d", "/c", r".\start.bat"])
            .current_dir(root)
            .creation_flags(CREATE_NEW_CONSOLE)
            .status()
            .map_err(|err| format!("Could not open start.bat.\n{err}"))?;
        return if status.success() {
            Ok(())
        } else {
            Err(format!(
                "Setup or startup ended with {status}. Open start.bat to see details."
            ))
        };
    }

    let mut app = Command::new(python);
    if isolated_inpaint {
        app.env("BT_RUST_INPAINT_EXE", &executable);
    }
    app.current_dir(root)
        .arg(script)
        .arg("--frozen")
        .args(args.into_iter().filter(|arg| arg != "--isolated-inpaint"))
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONFAULTHANDLER", "1")
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    // Use the app's existing log rotation and give each concurrent launch its own output.
    let log_dir = root.join("logs");
    let log_path = log_dir.join(format!("launcher-{}.log", std::process::id()));
    let logged = fs::create_dir_all(log_dir)
        .and_then(|()| fs::File::create(&log_path))
        .and_then(|file| Ok((file.try_clone()?, file)))
        .map(|(stdout, stderr)| app.stdout(stdout).stderr(stderr))
        .is_ok();

    let status = app
        .status()
        .map_err(|err| format!("Could not start Python.\n{err}"))?;
    if status.success() {
        return Ok(());
    }
    if logged {
        Err(format!(
            "BalloonsTranslator ended with {status}.\n\nLog file\n{}",
            log_path.display()
        ))
    } else {
        Err(format!(
            "BalloonsTranslator ended with {status}. Open start.bat to see details."
        ))
    }
}

fn supervise_inpaint_worker(args: &[OsString]) -> ! {
    let job = join_worker_job();
    let result = match &job {
        Ok(_) => run_inpaint_python(args),
        Err(err) => Err(io::Error::other(format!(
            "could not join the worker job: {err}"
        ))),
    };
    let code = match result {
        Ok(status) => status.code().unwrap_or(1),
        Err(err) => {
            let _ = writeln!(io::stderr().lock(), "Inpaint worker: {err}");
            1
        }
    };
    // Keep the job handle open until Windows tears down this process. Closing it
    // here would terminate the supervisor too, before it could report the code.
    process::exit(code)
}

fn run_inpaint_python(args: &[OsString]) -> io::Result<ExitStatus> {
    let parent = match args {
        [] => None,
        [pid] => Some(open_parent_process(pid)?),
        _ => return Err(io::Error::other("expected only the application process ID")),
    };
    let executable = env::current_exe()?;
    let root = executable
        .parent()
        .ok_or_else(|| io::Error::other("cannot locate the application folder"))?;
    let mut child = Command::new(root.join(r"venv\Scripts\python.exe"))
        .args([
            "-u",
            "-c",
            "import runpy; runpy.run_path('modules/inpaint/worker.py', run_name='__main__')",
        ])
        .current_dir(root)
        .env("BT_INPAINT_WORKER", "1")
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()?;

    if let Some(parent) = parent {
        let handles = [child.as_raw_handle(), parent.as_raw_handle()];
        // SAFETY: These owned process handles remain valid throughout the wait.
        let signaled = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, INFINITE) };
        if signaled == WAIT_OBJECT_0 + 1 {
            // The app can no longer drain its pipes. Exit to close the job promptly.
            process::exit(1);
        }
        if signaled != WAIT_OBJECT_0 {
            return Err(io::Error::last_os_error());
        }
    }
    child.wait()
}

fn open_parent_process(pid: &OsString) -> io::Result<OwnedHandle> {
    let pid = pid
        .to_str()
        .and_then(|value| value.parse::<u32>().ok())
        .filter(|&value| value != 0)
        .ok_or_else(|| io::Error::other("invalid application process ID"))?;
    // SAFETY: Request a non-inheritable handle with only permission to wait.
    let handle = unsafe { OpenProcess(SYNCHRONIZE, 0, pid) };
    if handle.is_null() {
        return Err(io::Error::other(format!(
            "could not watch the application process: {}",
            io::Error::last_os_error()
        )));
    }
    // SAFETY: The successful call returned a newly owned process handle.
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}

fn join_worker_job() -> io::Result<OwnedHandle> {
    let limits = JobExtendedLimits {
        basic_limit_information: JobBasicLimits {
            limit_flags: JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            ..Default::default()
        },
        ..Default::default()
    };
    // SAFETY: The unnamed job uses default, non-inheritable handle security.
    let job = unsafe { CreateJobObjectW(null(), null()) };
    if job.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: A non-null return is a new, owned job handle. The limits match
    // the Win32 layout and stay alive throughout SetInformationJobObject.
    let owner = unsafe { OwnedHandle::from_raw_handle(job) };
    if unsafe {
        SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            (&limits as *const JobExtendedLimits).cast(),
            size_of::<JobExtendedLimits>() as u32,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    // Join before spawning so the worker enters the job at creation. Windows can
    // nest compatible enclosing jobs. If it refuses, no worker has been started.
    // SAFETY: Both the job handle and the current process pseudo-handle are valid.
    if unsafe { AssignProcessToJobObject(job, GetCurrentProcess()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(owner)
}
