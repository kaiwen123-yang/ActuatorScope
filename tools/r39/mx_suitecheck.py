"""Graph, admission and recovery tests with no mutation of any experimental observation."""
from mx_suite import *
import unittest
import tempfile
import numpy as np
from unittest.mock import patch

class GraphTests(unittest.TestCase):
    def test_dag(self):
        self.assertEqual(len(PLAN),len(dependency_check(PLAN)))
        p,rec=profile()
        self.assertEqual(len(p),len(PLAN))
        self.assertEqual(sum(j[0]=="recheck" for j in p),int(rec))

    def test_invalid(self):
        with self.assertRaises(AssertionError):dependency_check([("gate",("pilot",),1,0)])
        with self.assertRaises(AssertionError):dependency_check([("gate",(),26,0)])
        with self.assertRaises(AssertionError):dependency_check([("gate",(),1,0)]*2)

    def test_resource_path(self):
        for workers,gpus in ((14,3),(23,4),(25,3)):
            p=PLAN
            names={k for k,*_ in p}
            done=set();todo=set(names)
            while todo:
                s,blocked=group_ready(p,todo,{},done,set(),workers,gpus)
                self.assertTrue(s)
                self.assertFalse(blocked)
                self.assertLessEqual(sum(c for k,_,c,_ in p if k in s),workers)
                self.assertLessEqual(sum(g for k,_,_,g in p if k in s),gpus)
                for n,r,_,_ in p:
                    if n in s:self.assertTrue(set(r)<=done)
                done.update(s);todo-=done
            self.assertEqual(done,names)

    def test_independent_failure(self):
        todo={k for k,*_ in PLAN}-{"wave"}
        done=set();failed={"wave"}
        while todo:
            s,b=group_ready(PLAN,todo,{},done,failed,23,4)
            self.assertTrue(s or b)
            done.update(s);failed.update(b);todo-=done|failed
        self.assertTrue({"test","inverse","finetune","longid","folds"}<=failed)
        self.assertTrue({"field","joint","transfer","drive","reject"}<=done)

    def test_running_reservation(self):
        s,b=group_ready(PLAN,{"field","learn","wave","ident"},{"offset":None},
                        {"pilot","folds"},set(),23,4)
        self.assertIn("field",s);self.assertNotIn("wave",s)
        self.assertNotIn("learn",s);self.assertFalse(b)

    def test_receipt_mutation(self):
        # Only an ephemeral fixture in RUN/tmp. No registered outputs are touched.
        with tempfile.TemporaryDirectory(dir=DIR.parent.parent/"tmp") as tmp:
            from mx_flow import scan
            p=Path(tmp)
            data=p/"run001/out"
            data.mkdir(parents=True)
            target=data/"result.json"
            write(target,{"a":1})
            write(p/"done.json",dict(exit=0,attempt="run001",files=scan(data)))
            self.assertEqual(verify(p),data)
            write(target,{"a":2})
            with self.assertRaises(ValueError):verify(p)

    def test_no_relaunch_when_covered(self):
        # Worker startup is mocked; this test cannot start a research job.
        import mx_suite
        with tempfile.TemporaryDirectory(dir=DIR.parent.parent/"tmp") as tmp:
            testpath=Path(tmp)
            with patch.object(mx_suite,"DIR",testpath),patch.object(mx_suite,"active",return_value=False),\
                patch.object(mx_suite,"summary",return_value={"state":"complete"}),\
                patch.object(mx_suite,"validate",return_value=True),patch.object(mx_suite,"wrappers",return_value=[0]),\
                patch.object(mx_suite,"audit")as a,patch.object(mx_suite.sp,"check_output")as starter:
                run(23,4);starter.assert_not_called();a.assert_called_once()

if __name__=="__main__":unittest.main()
