---
name: closeout
description: Owner-invoked closeout of an InferenceLab work package - status update and commit preparation, with a separate approval for each step.
argument-hint: "[work package]"
disable-model-invocation: true
---

# Close out a work package

Work package: $ARGUMENTS

## Authorization boundaries

These are four separate authorizations. Approval of one never implies the next:

1. **Documentation**: editing `docs/STATUS.md` (or any other document)
2. **Staging**: `git add` of an explicit list of paths
3. **Commit**: creating a commit with a specific message from the staged paths
4. **Push**: sending that commit to a named remote and branch

Invoking this skill grants none of them. Perform only the steps the owner has explicitly approved by name, in a message after you proposed them. The owner may approve several in one message; "looks good" or "approved" without naming steps is ambiguous, so ask.

Staging and commit approvals are for specific **content**, identified by the `APPROVAL` value that the check script below prints. They are not approvals of path names.

## 1. Inspect and propose, then stop

Read-only, in this order:

1. Check branch, `HEAD` and `git status --short --untracked-files=all`. At this point look at path names only. **Do not open files or print diffs yet.**
2. List every path proposed for the commit: modified, new and deleted, with both sides of a rename. Run the check script in `propose` mode on all of them. It scans the changed files for sensitive content before anything else.
3. If it reports `BLOCK`, report the path, line and rule only. **Never open, print, quote or diff a blocked file, and never repeat a matched value.** Propose nothing for staging until the owner resolves it.
4. If nothing is blocked, read the diffs and read the new text files. Look for anything sensitive the patterns would miss; a clean scan is not proof. Call out every `REVIEW` line, including binary and oversized files.
5. Read `docs/STATUS.md`.

Then present:

- changed paths, sorted into in scope for this work package and not in scope or unclear
- verification and review evidence that actually exists, and what was not run
- the proposed `docs/STATUS.md` change, following that file's "Maintaining this file" section
- the exact paths proposed for staging, a draft commit message, and the full `APPROVAL` value for those paths

If a documentation edit is approved and made, or the path list changes, the old `APPROVAL` value is void. Run `propose` again, present the new value and wait for staging approval of it.

If something is already staged that you did not expect, or an out-of-scope path is mixed in, say so first and propose nothing for staging until the owner resolves it.

**End your turn.**

## 2. Carry out only what was approved

Use the same paths and the `APPROVAL` value the owner approved. Each step needs its check to print `OK` immediately before or after it, as shown. Run `git add`, `git commit` and `git push` as their own commands, never inside a script or chained to a check, so that permission rules for them still apply.

**Staging**

1. `check-staging`. On `OK`:
2. `git --literal-pathspecs add -- <approved paths>`. Never `git add -A`, `git add .` or `git commit -a`.

**Commit**

1. `check-commit`. It compares the worktree bytes, the staged blobs, file modes, deletions, the set of staged paths, `HEAD` and the branch. On `OK`:
2. `git commit` with the approved message.
3. `check-result`. It confirms the new commit contains exactly the approved content. A hook can change what is committed, so do not skip this.

**Push**

1. `check-push`. It reverifies the approved commit and that it is the only commit that would be sent. On `OK` it prints a push command naming the commit by its full hash.
2. Show that command, then run it exactly as printed. Never force-push.

**On any `CLOSEOUT STOP`**: stop. Report the message and, if content changed, what changed (subject to the rule about blocked files). Nothing that follows is approved any more. Get a new `APPROVAL` value and new owner approval. Do not adjust files, unstage, amend, reset or retry to make a check pass.

If a step fails or is denied, stop and report. Do not retry another way or skip hooks. After the last approved step, report what was done and which of the four steps remain unapproved. Stop.

## The check script

Read-only: it never stages, commits or pushes, and it computes expected blobs in a temporary index and object directory. Run it from the project root, exactly as it appears here:

```powershell
$md = Get-Content -Raw -LiteralPath .claude\skills\closeout\SKILL.md
$check = [scriptblock]::Create([regex]::Match($md, '(?s)<!-- closeout-check:begin -->\s*```powershell\r?\n(.*?)```').Groups[1].Value)
& $check -Mode propose -Paths 'path/one.py', 'path/two.md'
# other modes: check-staging | check-commit | check-result | check-push, each with -Approval '<value>'
```

An `APPROVAL` value has two halves. The first binds `HEAD`, branch, paths, modes, deletions, raw worktree bytes and expected staged blobs. The second omits the raw bytes so it can still be checked against a commit. Expected blobs are produced by `git add` itself, so line-ending conversion and clean filters are accounted for.

<!-- closeout-check:begin -->
```powershell
param(
    [Parameter(Mandatory)][ValidateSet('propose', 'check-staging', 'check-commit', 'check-result', 'check-push')][string]$Mode,
    [Parameter(Mandatory)][string[]]$Paths,
    [string]$Approval
)
$ErrorActionPreference = 'Continue'

function Stop-Closeout([string]$Message) { throw "CLOSEOUT STOP: $Message" }
function Invoke-Git([string[]]$GitArgs) {
    $out = & git @GitArgs
    if ($LASTEXITCODE -ne 0) { Stop-Closeout "git $($GitArgs -join ' ') failed (exit $LASTEXITCODE)" }
    $out
}
function Get-TextId([string]$Text) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { -join ($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($Text)) | ForEach-Object { $_.ToString('x2') }) } finally { $sha.Dispose() }
}
function Split-Nul($Output) { @((@($Output) -join "`n") -split "`0" | Where-Object { $_ -ne '' }) }

function Get-RawId([string]$Path) {
    $full = Join-Path $root $Path
    if (-not (Test-Path -LiteralPath $full)) { return 'absent' }
    $item = Get-Item -LiteralPath $full -Force
    if ($item.PSIsContainer) { Stop-Closeout "'$Path' is a directory; list files individually" }
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { Stop-Closeout "'$Path' is a link or reparse point; the owner must handle it manually" }
    (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash.ToLower()
}

function Get-IndexEntry([string]$Path) {
    $rows = @(Invoke-Git @('--literal-pathspecs', 'ls-files', '-s', '--', $Path))
    if ($rows.Count -eq 0) { return 'deleted' }
    if ($rows.Count -ne 1 -or $rows[0] -notmatch '^(\d{6}) ([0-9a-f]{40,64}) 0\t') { Stop-Closeout "'$Path' has an unexpected or conflicted index entry" }
    "$($Matches[1]) $($Matches[2])"
}
function Get-TreeEntry([string]$Commit, [string]$Path) {
    $rows = @(Invoke-Git @('--literal-pathspecs', 'ls-tree', $Commit, '--', $Path))
    if ($rows.Count -eq 0) { return 'deleted' }
    if ($rows.Count -ne 1 -or $rows[0] -notmatch '^(\d{6}) \S+ ([0-9a-f]{40,64})\t') { Stop-Closeout "'$Path' has an unexpected tree entry" }
    "$($Matches[1]) $($Matches[2])"
}

# What `git add` would stage, computed without touching the real index or object store.
function Get-ExpectedEntries {
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('closeout-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path "$tmp\objects" | Out-Null
    $saved = @{}
    foreach ($n in 'GIT_INDEX_FILE', 'GIT_OBJECT_DIRECTORY', 'GIT_ALTERNATE_OBJECT_DIRECTORIES') { $saved[$n] = [Environment]::GetEnvironmentVariable($n, 'Process') }
    try {
        $index = [IO.Path]::GetFullPath((Join-Path $root (Invoke-Git @('rev-parse', '--git-path', 'index'))))
        $objects = [IO.Path]::GetFullPath((Join-Path $root (Invoke-Git @('rev-parse', '--git-path', 'objects'))))
        Copy-Item -LiteralPath $index -Destination "$tmp\index"
        $env:GIT_INDEX_FILE = "$tmp\index"
        $env:GIT_OBJECT_DIRECTORY = "$tmp\objects"
        $env:GIT_ALTERNATE_OBJECT_DIRECTORIES = $objects
        Invoke-Git (@('--literal-pathspecs', 'add', '-A', '--') + $list) | Out-Null
        $result = @{}
        foreach ($p in $list) { $result[$p] = Get-IndexEntry $p }
        $result
    }
    finally {
        foreach ($n in $saved.Keys) { [Environment]::SetEnvironmentVariable($n, $saved[$n], 'Process') }
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# Reports path, line and rule name only. Matched text is never written out.
function Find-Sensitive {
    $blockNames = [ordered]@{
        'environment file'           = '(^|/)\.env(\.(?!example$)[^/]*)?$'
        'key or certificate file'    = '\.(pem|pfx|p12|key)$'
        'credential file name'       = '(^|/)(auth\.json|\.credentials\.json|id_rsa|id_ed25519)$'
        'weights or database file'   = '\.(safetensors|pt|pth|ckpt|onnx|gguf|db|sqlite|sqlite3)$'
    }
    $blockText = [ordered]@{
        'private key block'    = '-----BEGIN [A-Z ]*PRIVATE KEY-----'
        'AWS access key'       = 'AKIA[0-9A-Z]{16}'
        'GitHub token'         = '(gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})'
        'OpenAI/Anthropic key' = '\bsk-[A-Za-z0-9_\-]{20,}'
        'Hugging Face token'   = '\bhf_[A-Za-z0-9]{30,}'
        'JSON web token'       = 'eyJ[A-Za-z0-9_\-]{15,}\.eyJ[A-Za-z0-9_\-]{15,}\.'
    }
    $reviewText = [ordered]@{
        'assigned secret-like value' = '(?i)(api[_-]?key|secret|token|passw(or)?d)["'']?\s*[:=]\s*["''][^"''\s]{16,}["'']'
        'credentials in a URL'       = '://[^/\s:@''"]+:[^/\s:@''"]+@'
    }
    foreach ($p in $list) {
        $full = Join-Path $root $p
        if (-not (Test-Path -LiteralPath $full)) { continue }
        foreach ($rule in $blockNames.Keys) { if ($p -match $blockNames[$rule]) { "BLOCK  $p  ($rule)" } }
        if ((Get-Item -LiteralPath $full -Force).Length -gt 5MB) { "REVIEW $p  (over 5 MB, contents not scanned)"; continue }
        $bytes = [IO.File]::ReadAllBytes($full)
        if ([Array]::IndexOf($bytes, [byte]0) -ge 0) { "REVIEW $p  (binary or UTF-16 content)" }
        $texts = @([Text.Encoding]::GetEncoding(28591).GetString($bytes), [IO.File]::ReadAllText($full))
        foreach ($set in @(@('BLOCK ', $blockText), @('REVIEW', $reviewText))) {
            foreach ($rule in $set[1].Keys) {
                foreach ($t in $texts) {
                    $m = [regex]::Match($t, $set[1][$rule])
                    if ($m.Success) {
                        $line = $t.Substring(0, $m.Index).Split("`n").Count
                        "$($set[0]) ${p}:$line  ($rule)"
                        break
                    }
                }
            }
        }
    }
}

function Get-Ids([string]$Base, [hashtable]$Entries, [switch]$WithRaw) {
    $blob = "head $Base`nbranch $branch`n"
    foreach ($p in $list) { $blob += "path $p | $($Entries[$p])`n" }
    $ids = @{ Blob = Get-TextId $blob }
    if ($WithRaw) {
        $full = $blob
        foreach ($p in $list) { $full += "raw $p | $(Get-RawId $p)`n" }
        $ids.Full = Get-TextId $full
    }
    $ids
}

$root = (Invoke-Git @('rev-parse', '--show-toplevel')) -replace '/', '\'
Push-Location -LiteralPath $root
try {
    $clean = @($Paths | ForEach-Object { $_ -replace '\\', '/' })
    foreach ($p in $clean) {
        if ([IO.Path]::IsPathRooted($p) -or $p -match '(^|/)\.\.(/|$)' -or $p -match '^\./') { Stop-Closeout "'$p' is not a plain repository-relative path" }
    }
    $list = [string[]]@($clean | Select-Object -Unique)
    [Array]::Sort($list, [StringComparer]::Ordinal)

    $branch = & git symbolic-ref -q --short HEAD
    if (-not $branch) { Stop-Closeout 'HEAD is detached' }
    $head = Invoke-Git @('rev-parse', 'HEAD')
    $staged = @(Split-Nul (Invoke-Git @('diff', '--cached', '--name-only', '--no-renames', '-z')))

    if ($Mode -ne 'propose') {
        if ($Approval -notmatch '^([0-9a-f]{64})\.([0-9a-f]{64})$') { Stop-Closeout 'a full APPROVAL value is required' }
        $wantFull = $Matches[1]; $wantBlob = $Matches[2]
    }

    switch ($Mode) {
        'propose' {
            if ($staged.Count) { Stop-Closeout "paths are already staged: $($staged -join ', ')" }
            $findings = @(Find-Sensitive)
            $findings
            if ($findings -match '^BLOCK') { Stop-Closeout 'sensitive content or file type found; no APPROVAL value issued' }
            $expected = Get-ExpectedEntries
            foreach ($p in $list) {
                $before = Get-TreeEntry $head $p
                if ($before -eq $expected[$p]) { Stop-Closeout "'$p' has no change to commit" }
                $kind = if ($before -eq 'deleted') { 'added' } elseif ($expected[$p] -eq 'deleted') { 'deleted' } else { 'modified' }
                "  $kind  $p  [$($expected[$p])]"
            }
            $ids = Get-Ids $head $expected -WithRaw
            "branch   $branch"
            "HEAD     $head"
            "APPROVAL $($ids.Full).$($ids.Blob)"
        }
        'check-staging' {
            if ($staged.Count) { Stop-Closeout "paths are already staged: $($staged -join ', ')" }
            $ids = Get-Ids $head (Get-ExpectedEntries) -WithRaw
            if ($ids.Full -ne $wantFull -or $ids.Blob -ne $wantBlob) { Stop-Closeout 'HEAD, branch, paths, modes or content differ from what was approved' }
            'OK  worktree matches the approval; staging these paths is safe'
        }
        'check-commit' {
            if (($staged | Sort-Object) -join "`n" -cne (($list | Sort-Object) -join "`n")) { Stop-Closeout "staged paths differ from the approved paths. Staged: $($staged -join ', ')" }
            $entries = @{}
            foreach ($p in $list) { $entries[$p] = Get-IndexEntry $p }
            $ids = Get-Ids $head $entries -WithRaw
            if ($ids.Blob -ne $wantBlob) { Stop-Closeout 'HEAD, branch or staged blobs/modes differ from what was approved' }
            if ($ids.Full -ne $wantFull) { Stop-Closeout 'a worktree file changed after approval' }
            'OK  index and worktree match the approval; committing is safe'
        }
        default {
            $parents = @((Invoke-Git @('rev-list', '--parents', '-n', '1', 'HEAD')) -split ' ')
            if ($parents.Count -ne 2) { Stop-Closeout 'HEAD is not an ordinary single-parent commit' }
            $changed = @(Split-Nul (Invoke-Git @('diff-tree', '--no-commit-id', '--name-only', '-r', '--no-renames', '-z', 'HEAD')))
            if (($changed | Sort-Object) -join "`n" -cne (($list | Sort-Object) -join "`n")) { Stop-Closeout "the commit touches different paths than approved. Commit: $($changed -join ', ')" }
            $entries = @{}
            foreach ($p in $list) { $entries[$p] = Get-TreeEntry $head $p }
            if ((Get-Ids $parents[1] $entries).Blob -ne $wantBlob) { Stop-Closeout 'the commit parent, branch, blobs or modes differ from what was approved' }
            if ($Mode -eq 'check-result') { "OK  commit $head contains exactly the approved content" }
            else {
                $remote = & git config --get "branch.$branch.remote"
                $merge = & git config --get "branch.$branch.merge"
                if (-not $remote -or $merge -notmatch '^refs/heads/.+') { Stop-Closeout "branch '$branch' has no upstream configured; ask the owner for the destination" }
                $outgoing = @(Invoke-Git @('rev-list', '@{upstream}..HEAD'))
                if ($outgoing.Count -ne 1 -or $outgoing[0] -ne $head) { Stop-Closeout "a push would send $($outgoing.Count) commits, not only the approved one" }
                "OK  only the approved commit would be sent"
                "git push $remote ${head}:$merge"
            }
        }
    }
}
finally { Pop-Location }
```
<!-- closeout-check:end -->
