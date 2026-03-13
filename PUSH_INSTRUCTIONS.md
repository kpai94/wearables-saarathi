# Push wearables-saarathi from outside OneDrive

Your repo is in OneDrive, which can interrupt git operations ("Interrupted system call"). Push from a folder **outside** OneDrive.

## Option A: Copy, repack, push (keeps history)

Run in **Terminal.app** (not Cursor):

```bash
# 1. Create a temp folder outside OneDrive
mkdir -p ~/push-temp
cd ~/push-temp

# 2. Copy the entire repo (including .git)
cp -R "/Users/kapai/Library/CloudStorage/OneDrive-Adobe/Desktop/Work/recreational/metaAi/wearables-saarathi" .

cd wearables-saarathi

# 3. Repack objects (may help with corruption)
git gc --aggressive --prune=now

# 4. Push
GIT_SSH_COMMAND="ssh -o ServerAliveInterval=60 -o ServerAliveCountMax=10" git push origin main

# 5. Clean up
cd ~
rm -rf ~/push-temp
```

## Option B: Fresh repo with new objects (if Option A still fails)

```bash
mkdir -p ~/push-temp
cd ~/push-temp

# Copy files only (no .git)
rsync -a --exclude='.git' "/Users/kapai/Library/CloudStorage/OneDrive-Adobe/Desktop/Work/recreational/metaAi/wearables-saarathi/" wearables-saarathi-fresh/
cd wearables-saarathi-fresh

# Fresh git
git init
git remote add origin git@github-personal:kpai94/wearables-saarathi.git
git add .
git commit -m "Initial commit: move content from saarathi"
git branch -M main

# Push (may need to force if remote has failed partial pushes)
git push -u origin main
# If it says non-fast-forward: git push -u origin main --force

cd ~
rm -rf ~/push-temp
```

## After a successful push

Your `wearables-saarathi` folder in OneDrive will be out of sync with GitHub. Either:

- **Replace it**: Delete the OneDrive copy and clone fresh:  
  `git clone git@github-personal:kpai94/wearables-saarathi.git`
- **Or** pull the pushed history into the OneDrive copy (may still hit OneDrive issues).
