#!/usr/bin/env bash
# Script Inspeksi cgroup v2 & Resource Sistem Operasi pada Pod AI Inference Service.
# Mengumpulkan bukti langsung:
#   1. CFS CPU quota & throttling (/sys/fs/cgroup/cpu.max, cpu.stat)
#   2. Manajemen Memori & OOM Killer (/sys/fs/cgroup/memory.max, memory.current, memory.events)
#   3. Isolasi namespaces & proses (ps aux, ls -la /proc/1/ns)
#   4. Status HPA, Pod restarts (OOMKilled), dan kubectl top pods

set -euo pipefail

NAMESPACE="${NAMESPACE:-sentimentflow}"
POD=$(kubectl get pods -n "${NAMESPACE}" -l app=inference-service -o jsonpath='{.items[0].metadata.name}')

echo "================================================================"
echo " INSPEKSI CGROUP V2 & OS RESOURCE: Pod ${POD} (ns: ${NAMESPACE})"
echo "================================================================"

echo ""
echo "--- [1] CPU Limit (CFS Quota: cpu.max) & Throttling (cpu.stat) ---"
kubectl exec -n "${NAMESPACE}" "${POD}" -c inference -- sh -c '
  echo "cpu.max:" && cat /sys/fs/cgroup/cpu.max 2>/dev/null || true
  echo "cpu.stat:" && cat /sys/fs/cgroup/cpu.stat 2>/dev/null || true
'

echo ""
echo "--- [2] Memory Limit (memory.max), Current & OOM Events ---"
kubectl exec -n "${NAMESPACE}" "${POD}" -c inference -- sh -c '
  echo "memory.max:" && cat /sys/fs/cgroup/memory.max 2>/dev/null || true
  echo "memory.current:" && cat /sys/fs/cgroup/memory.current 2>/dev/null || true
  echo "memory.events:" && cat /sys/fs/cgroup/memory.events 2>/dev/null || true
'

echo ""
echo "--- [3] Isolasi Namespaces & UID Non-Root ---"
kubectl exec -n "${NAMESPACE}" "${POD}" -c inference -- sh -c '
  echo "User ID:" && id
  echo "Namespaces PID 1:" && ls -la /proc/1/ns 2>/dev/null || true
'

echo ""
echo "--- [4] Status Pod, Restart/OOMKilled, HPA, dan kubectl top ---"
kubectl get pods -n "${NAMESPACE}" -l app=inference-service -o wide
kubectl get hpa -n "${NAMESPACE}"
kubectl top pods -n "${NAMESPACE}" || echo "(metrics-server belum siap)"
kubectl describe pod -n "${NAMESPACE}" "${POD}" | grep -E "State:|Last State:|Reason:|Restart Count:|Limits:|Requests:" -A 2 || true
