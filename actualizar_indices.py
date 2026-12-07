import sys,time,subprocess,uno
from com.sun.star.beans import PropertyValue
src,dst=sys.argv[1:3]
pr=subprocess.Popen(['soffice','--headless','--invisible','--norestore','--accept=socket,host=localhost,port=2002;urp;'])
ctx=None
for _ in range(40):
    try:
        ctx=uno.getComponentContext(); r=ctx.ServiceManager.createInstanceWithContext('com.sun.star.bridge.UnoUrlResolver',ctx)
        ctx=r.resolve('uno:socket,host=localhost,port=2002;urp;StarOffice.ComponentContext'); break
    except Exception: time.sleep(1)
desk=ctx.ServiceManager.createInstanceWithContext('com.sun.star.frame.Desktop',ctx)
P=lambda n,v:(lambda p:(setattr(p,'Name',n),setattr(p,'Value',v),p)[2])(PropertyValue())
doc=desk.loadComponentFromURL('file://'+src,'_blank',0,(P('Hidden',True),))
for _ in range(2):   # dos pasadas: el índice cambia el número de páginas
    idx=doc.getDocumentIndexes()
    for i in range(idx.getCount()): idx.getByIndex(i).update()
print('índices actualizados:',idx.getCount())
doc.storeToURL('file://'+dst,(P('FilterName','MS Word 2007 XML'),))
doc.close(True); pr.terminate()
